package util;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * AsyncPatternSink — zero-allocation pattern writer.
 *
 * Core idea: eliminate per-pattern String / char[] allocation.
 *   Each ForkJoin worker encodes patterns directly into a thread-local byte[]
 *   buffer using integer-to-ASCII routines.  When the buffer fills, the thread
 *   acquires a shared lock and writes a bulk chunk to a FileChannel.
 *
 * Memory profile:
 *   Per-thread buffer : FLUSH_BYTES (1 MB)   → 9 threads = 9 MB
 *   FileChannel       : OS page cache, no Java heap
 *   Allocation rate   : ~0 per pattern (no String, no char[], no queue node)
 *   G1GC pressure     : near-zero → committed heap stays small
 *
 * Discard mode (output = "NUL"):
 *   emit() counts patterns only; no encoding, no I/O.
 */
public final class AsyncPatternSink implements AutoCloseable {

    private static final int FLUSH_BYTES = 1 << 20; // 1 MB per thread buffer

    private final FileChannel channel;
    private final ReentrantLock writeLock;
    private final AtomicLong emitCount;
    private final boolean discardMode;
    private final CopyOnWriteArrayList<ThreadState> allStates;
    private final ThreadLocal<ThreadState> local;

    public AsyncPatternSink(Path outputPath) throws IOException {
        String fname = outputPath.getFileName().toString();
        this.discardMode = fname.equalsIgnoreCase("NUL") || fname.equals("nul");
        this.emitCount   = new AtomicLong(0L);
        this.allStates   = new CopyOnWriteArrayList<>();
        this.writeLock   = new ReentrantLock();

        if (discardMode) {
            this.channel = null;
            this.local   = null;
        } else {
            java.nio.file.Path parent = outputPath.getParent();
            if (parent != null) java.nio.file.Files.createDirectories(parent);
            this.channel = FileChannel.open(outputPath,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.WRITE,
                    StandardOpenOption.TRUNCATE_EXISTING);
            this.local = ThreadLocal.withInitial(() -> {
                ThreadState s = new ThreadState();
                allStates.add(s);
                return s;
            });
        }
    }

    /**
     * Zero-allocation emit: encodes the pattern directly into a thread-local
     * byte buffer.  Flushes to disk when the buffer is full.
     * In discard mode: increments counter only.
     *
     * @param actions  item sequence (not null, length >= 1)
     * @param support  absolute support count
     * @param ws       weighted support (6 decimal places in output)
     */
    public void emit(int[] actions, int support, double ws) {
        emitCount.incrementAndGet();
        if (discardMode) return;

        ThreadState s = local.get();
        byte[] b = s.buf;
        int p = s.pos;

        // Encode: "a1 -1 a2 -1 ... #SUP: <sup> #WS: <ws>\n"
        for (int a : actions) {
            p = writeInt(b, p, a);
            b[p++] = ' '; b[p++] = '-'; b[p++] = '1'; b[p++] = ' ';
        }
        b[p++]='#'; b[p++]='S'; b[p++]='U'; b[p++]='P'; b[p++]=':'; b[p++]=' ';
        p = writeInt(b, p, support);
        b[p++]=' '; b[p++]='#'; b[p++]='W'; b[p++]='S'; b[p++]=':'; b[p++]=' ';
        p = writeDouble6(b, p, ws);
        b[p++] = '\n';

        s.pos = p;
        if (p >= FLUSH_BYTES - 512) flushState(s); // guard: max pattern < 512 bytes
    }

    /** Flush one thread's buffer to the shared FileChannel under lock. */
    private void flushState(ThreadState s) {
        if (s.pos == 0) return;
        ByteBuffer bb = ByteBuffer.wrap(s.buf, 0, s.pos);
        writeLock.lock();
        try {
            while (bb.hasRemaining()) channel.write(bb);
        } catch (IOException e) {
            throw new RuntimeException("Pattern write failed", e);
        } finally {
            writeLock.unlock();
        }
        s.pos = 0;
    }

    /** True when output is a null device — callers may skip formatting work. */
    public boolean isDiscardMode() { return discardMode; }

    @Override public void close() throws IOException {
        if (channel == null) return;
        // Flush all thread-local buffers (all FJ tasks finished before close())
        for (ThreadState s : allStates) flushState(s);
        channel.force(false);
        channel.close();
    }

    public long getEmitCount()        { return emitCount.get(); }
    public int  getPendingQueueSize() { return 0; } // no queue

    // ── Encoding helpers — write directly to byte[], zero allocation ──────────

    /** Writes a non-negative integer as ASCII decimal digits. */
    static int writeInt(byte[] b, int p, int v) {
        if (v == 0) { b[p++] = '0'; return p; }
        int start = p;
        while (v > 0) { b[p++] = (byte)('0' + v % 10); v /= 10; }
        // Reverse digits in-place
        for (int i = start, j = p-1; i < j; i++, j--) {
            byte t = b[i]; b[i] = b[j]; b[j] = t;
        }
        return p;
    }

    /** Writes a double value with exactly 6 decimal places. */
    static int writeDouble6(byte[] b, int p, double v) {
        long scaled   = Math.round(v * 1_000_000L);
        long intPart  = scaled / 1_000_000L;
        long fracPart = scaled % 1_000_000L;
        p = writeInt(b, p, (int) intPart);
        b[p++] = '.';
        // Always emit 6 digits (left-pad with zeros if needed)
        int fstart = p;
        p = writeInt(b, p, (int) fracPart);
        int written = p - fstart;
        if (written < 6) {
            // Shift written digits right to make room for leading zeros
            System.arraycopy(b, fstart, b, fstart + (6 - written), written);
            for (int i = 0; i < 6 - written; i++) b[fstart + i] = '0';
            p = fstart + 6;
        }
        return p;
    }

    /** Per-thread write buffer — never shared, no synchronisation needed. */
    private static final class ThreadState {
        final byte[] buf = new byte[FLUSH_BYTES + 1024]; // +1024 safety margin
        int pos = 0;
    }
}
