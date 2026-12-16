package database;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.Arrays;

public class ClickstreamDatabase {

    private int[][]  sequences;
    private double[] sequenceWeights;
    private double   totalWeight;
    private double   invTotalWeight;
    private int      maxActionId;
    private int      maxSequenceLength;
    private int      size;

    // flatAppearances[aid] = [sid0, pos0, sid1, pos1, ...]  (all occurrences)
    private int[][] flatAppearances;
    private int[]   appearanceCount;

    /**
     * Precomputed weighted support per item: wsCache[aid] = ws(aid).
     * Built in one O(totalOccurrences) pass after computeSequenceWeights().
     * Makes getWeightedSupport() O(1) instead of O(occurrenceCount).
     * Critical for WCMAP.build() which calls getWeightedSupport() for every item.
     */
    private double[] wsCache;

    // Reusable instance-level parse buffer (avoids Java pass-by-value resize bug)
    private int[] parseBuf = new int[1024];
    private int   parsedLen;

    public ClickstreamDatabase() {}

    // ═══════════════════════════════════════════════════════════════════════
    // Public API
    // ═══════════════════════════════════════════════════════════════════════

    public void load(String dbPath, String weightPath) throws IOException {
        System.out.println("[CDB] Loading database: " + dbPath);
        firstPassScan(dbPath);
        System.out.println("[CDB] Loaded " + size + " sequences, maxItem=" + maxActionId
                + ", maxSeqLen=" + maxSequenceLength);
        ActionWeightTable awt = new ActionWeightTable();
        awt.load(weightPath);
        computeSequenceWeights(awt.getWeightsArray());
        buildWsCache(); // O(totalOccurrences): makes getWeightedSupport() O(1)
        System.out.printf("[CDB] CDB_w = %.6f%n", totalWeight);
    }

    /** Release raw sequences[][] after WCMAP build — saves 30-300 MB. */
    public void freeSequences() { this.sequences = null; }

    // ═══════════════════════════════════════════════════════════════════════
    // Two-pass loader
    // ═══════════════════════════════════════════════════════════════════════

    private void firstPassScan(String path) throws IOException {
        int seqCount   = 0;
        int localMax   = 0;
        int localMaxLen = 0;
        int[] occCount = new int[1 << 14]; // grows dynamically

        // ── Pass 1: count total occurrences per item ───────────────────────
        try (BufferedReader br = new BufferedReader(new FileReader(path), 1 << 20)) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isEmpty()) continue;
                char fc = line.charAt(0);
                if (fc == '#' || fc == '%' || fc == '@') continue;
                parseLine(line);
                if (parsedLen == 0) continue;
                seqCount++;
                if (parsedLen > localMaxLen) localMaxLen = parsedLen;
                for (int k = 0; k < parsedLen; k++) {
                    int aid = parseBuf[k];
                    if (aid > localMax) localMax = aid;
                    if (aid >= occCount.length)
                        occCount = Arrays.copyOf(occCount,
                                Math.max(aid + 1, occCount.length << 1));
                    occCount[aid]++;
                }
            }
        }

        this.size              = seqCount;
        this.maxActionId       = localMax;
        this.maxSequenceLength = localMaxLen;

        appearanceCount = new int[localMax + 1];
        flatAppearances = new int[localMax + 1][];
        for (int aid = 1; aid <= localMax; aid++) {
            int cnt = (aid < occCount.length) ? occCount[aid] : 0;
            if (cnt > 0) flatAppearances[aid] = new int[cnt * 2];
        }

        sequences       = new int[seqCount][];
        sequenceWeights = new double[seqCount];

        // ── Pass 2: fill flatAppearances and sequences ─────────────────────
        int sid = 0;
        try (BufferedReader br = new BufferedReader(new FileReader(path), 1 << 20)) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isEmpty()) continue;
                char fc = line.charAt(0);
                if (fc == '#' || fc == '%' || fc == '@') continue;
                parseLine(line);
                if (parsedLen == 0) continue;

                int[] seqArr = Arrays.copyOf(parseBuf, parsedLen);
                sequences[sid] = seqArr;

                for (int pos = 0; pos < parsedLen; pos++) {
                    int aid = seqArr[pos];
                    int idx = appearanceCount[aid] * 2;
                    flatAppearances[aid][idx]     = sid;
                    flatAppearances[aid][idx + 1] = pos + 1; // 1-based
                    appearanceCount[aid]++;
                }
                sid++;
            }
        }
    }

    /**
     * Parse one line into {@code parseBuf}, set {@code parsedLen}.
     * Uses instance field so resizing is safe (no Java pass-by-value trap).
     * Handles SPMF format: positive items, -1 = separator, -2 = end-of-seq.
     */
    private void parseLine(String line) {
        parsedLen = 0;
        int n = line.length(), i = 0;
        while (i < n) {
            while (i < n && line.charAt(i) == ' ') i++;
            if (i >= n) break;
            boolean neg = (line.charAt(i) == '-');
            if (neg) i++;
            int val = 0;
            while (i < n && line.charAt(i) >= '0' && line.charAt(i) <= '9')
                val = val * 10 + (line.charAt(i++) - '0');
            if (neg) val = -val;
            if (val == -2) break;
            if (val > 0) {
                if (parsedLen == parseBuf.length)
                    parseBuf = Arrays.copyOf(parseBuf, parseBuf.length << 1);
                parseBuf[parsedLen++] = val;
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Weight computation
    // ═══════════════════════════════════════════════════════════════════════

    private void computeSequenceWeights(double[] actionWeights) {
        totalWeight = 0.0;
        for (int i = 0; i < size; i++) {
            int[]  seq = sequences[i];
            double ws  = 0.0;
            for (int aid : seq)
                ws += (actionWeights.length == 0) ? 1.0 : ((aid < actionWeights.length) ? actionWeights[aid] : 0.0);
            double cw = (seq.length > 0) ? (ws / seq.length) : 0.0;
            sequenceWeights[i] = cw;
            totalWeight += cw;
        }
        invTotalWeight = (totalWeight > 0.0) ? (1.0 / totalWeight) : 0.0;
    }

    /**
     * Build wsCache[aid] = ws(aid) in one O(totalOccurrences) sequential pass.
     * Each flat array is already sorted by sid, so we only count each sid once.
     */
    private void buildWsCache() {
        wsCache = new double[maxActionId + 1];
        for (int aid = 1; aid <= maxActionId; aid++) {
            int[] flat = flatAppearances[aid];
            if (flat == null) continue;
            int cnt    = appearanceCount[aid];
            double acc = 0.0;
            int prevSid = -1;
            for (int i = 0; i < cnt; i++) {
                int sid = flat[i * 2];
                if (sid != prevSid) { acc += sequenceWeights[sid]; prevSid = sid; }
            }
            wsCache[aid] = (totalWeight > 0.0) ? acc / totalWeight : 0.0;
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Zero-allocation accessors
    // ═══════════════════════════════════════════════════════════════════════

    /** Direct flat buffer: [sid0,pos0, sid1,pos1, ...]. May be null. */
    public int[] getAppearancesFlat(int aid) {
        return (aid >= 1 && aid < flatAppearances.length) ? flatAppearances[aid] : null;
    }

    public int getOccurrenceCount(int aid) {
        return (aid >= 1 && aid < appearanceCount.length) ? appearanceCount[aid] : 0;
    }

    /** Legacy — allocates; avoid in hot paths. */
    public java.util.List<int[]> getAppearances(int actionId) {
        int[] flat = getAppearancesFlat(actionId);
        if (flat == null) return null;
        int cnt = getOccurrenceCount(actionId);
        if (cnt == 0) return null;
        java.util.List<int[]> r = new java.util.ArrayList<>(cnt);
        for (int i = 0; i < cnt; i++) r.add(new int[]{flat[i*2], flat[i*2+1]});
        return r;
    }

    public int      getSize()                  { return size; }
    public int[]    getSequence(int sid)       { return sequences != null ? sequences[sid] : null; }
    public double   getSequenceWeight(int sid) { return sequenceWeights[sid]; }
    public double[] getSequenceWeightsArray()  { return sequenceWeights; }
    public double   getTotalWeight()            { return totalWeight; }
    public double   getInvTotalWeight()        { return invTotalWeight; }
    public int      getMaxActionId()            { return maxActionId; }
    public int      getMaxSequenceLength()     { return maxSequenceLength; }

    /**
     * Returns a primitive int[] of all action IDs that have at least one occurrence.
     * Zero boxing/unboxing — O(maxActionId) two-pass scan.
     * Sorted ascending (IDs are stored 1..maxActionId in order).
     */
    public int[] getActionIdsArray() {
        int count = 0;
        for (int aid = 1; aid <= maxActionId; aid++)
            if (aid < flatAppearances.length && flatAppearances[aid] != null
                    && appearanceCount[aid] > 0) count++;
        int[] ids = new int[count];
        int   i   = 0;
        for (int aid = 1; aid <= maxActionId; aid++)
            if (aid < flatAppearances.length && flatAppearances[aid] != null
                    && appearanceCount[aid] > 0) ids[i++] = aid;
        return ids;
    }

    /** Legacy — allocates a HashSet; prefer getActionIdsArray() in hot paths. */
    public java.util.Set<Integer> getAllActionIds() {
        int[] arr = getActionIdsArray();
        java.util.Set<Integer> s = new java.util.HashSet<>(arr.length * 2);
        for (int aid : arr) s.add(aid);
        return s;
    }

    /**
     * Returns precomputed weighted support for the given action.
     * O(1) — reads from wsCache[].
     * (Previously: O(occurrenceCount) scan of flat array.)
     */
    public double getWeightedSupport(int aid) {
        if (aid < 1 || wsCache == null || aid >= wsCache.length) return 0.0;
        return wsCache[aid];
    }

    public int getRawCount(int aid) { return getOccurrenceCount(aid); }
}

