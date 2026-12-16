package algorithm;

import database.ClickstreamDatabase;
import util.AsyncPatternSink;
import java.io.IOException;

public class AlgoWPrefixSpan {
    private ClickstreamDatabase db;
    private AsyncPatternSink out;
    private double minWS;
    private long startTime;
    private long runtime;
    private long patternCount;
    private int maxItem;
    private double totalWeight;

    // We use a global token array to quickly check if an item has been seen in the current sequence
    private int[] seenTokens;
    private int currentToken = 0;

    public void run(ClickstreamDatabase db, double minWS, int threads, AsyncPatternSink out) throws IOException {
        // Execution is single-threaded for deterministic output order; `threads` is kept for CLI compatibility.
        this.db = db;
        this.minWS = minWS;
        this.out = out;
        this.maxItem = db.getMaxActionId();
        this.totalWeight = db.getTotalWeight();
        this.patternCount = 0;
        this.startTime = System.currentTimeMillis();
        
        this.seenTokens = new int[maxItem + 1];

        int seqCount = db.getSize();
        int[] initialSids = new int[seqCount];
        int[] initialPoss = new int[seqCount];
        int count = 0;
        for (int i = 0; i < seqCount; i++) {
            if (db.getSequence(i) != null && db.getSequence(i).length > 0) {
                initialSids[count] = i;
                initialPoss[count] = 0;
                count++;
            }
        }

        int[] prefix = new int[db.getMaxSequenceLength()];
        prefixSpan(prefix, 0, initialSids, initialPoss, count);

        this.runtime = System.currentTimeMillis() - startTime;
    }

    private void prefixSpan(int[] prefix, int prefixLen, int[] sids, int[] poss, int count) throws IOException {
        double[] ws = new double[maxItem + 1];
        
        // Count weighted support of items
        for (int i = 0; i < count; i++) {
            int sid = sids[i];
            int pos = poss[i];
            int[] seq = db.getSequence(sid);
            double weight = db.getSequenceWeight(sid);
            
            currentToken++;
            for (int p = pos; p < seq.length; p++) {
                int item = seq[p];
                if (seenTokens[item] != currentToken) {
                    seenTokens[item] = currentToken;
                    ws[item] += weight;
                }
            }
        }

        double minSupAbs = minWS * totalWeight;

        // For each frequent item, project database and recurse
        for (int item = 1; item <= maxItem; item++) {
            if (ws[item] >= minSupAbs) {
                // Output pattern
                prefix[prefixLen] = item;
                
                int[] patternToEmit = new int[prefixLen + 1];
                System.arraycopy(prefix, 0, patternToEmit, 0, prefixLen + 1);
                out.emit(patternToEmit, 0, ws[item] / totalWeight);
                patternCount++;

                // Build projected database
                int[] newSids = new int[count];
                int[] newPoss = new int[count];
                int newCount = 0;

                for (int i = 0; i < count; i++) {
                    int sid = sids[i];
                    int pos = poss[i];
                    int[] seq = db.getSequence(sid);
                    
                    // Find first occurrence of item after pos
                    for (int p = pos; p < seq.length; p++) {
                        if (seq[p] == item) {
                            if (p + 1 < seq.length) { // Only keep if there are elements left
                                newSids[newCount] = sid;
                                newPoss[newCount] = p + 1;
                                newCount++;
                            }
                            break;
                        }
                    }
                }

                if (newCount > 0) {
                    prefixSpan(prefix, prefixLen + 1, newSids, newPoss, newCount);
                }
            }
        }
    }

    public long getRuntimeMs() { return runtime; }
    public long getFrequentPatternCount() { return patternCount; }
}
