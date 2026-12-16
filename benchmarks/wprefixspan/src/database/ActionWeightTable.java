package database;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;

/**
 * ============================================================
 * CLASS: ActionWeightTable
 * ============================================================
 * SOURCE: Paper 2
 * Paper 2: "Efficient methods for mining weighted clickstream
 *           patterns" — Huynh et al., ESWA 2020 (doi: 10.1016/j.eswa.2019.112993)
 *
 * DESCRIPTION:
 *   Loads an optional weight file that maps action IDs to
 *   their semantic weights. If the weight file is missing or
 *   empty, the loader falls back to STANDARD (unweighted) mode
 *   where all action weights equal 1.0.
 *
 *   File format (one entry per line, '#' lines are comments):
 *       # action_id weight
 *       1 0.5
 *       2 0.9
 *       ...
 *
 *   Weights are stored in a flat double[] array indexed by
 *   action ID for O(1) lookup with no boxing overhead.
 *
 * TIME COMPLEXITY:  O(A) to load, O(1) to query
 * SPACE COMPLEXITY: O(maxActionId)
 *
 * RELATED CLASSES:
 *   - ClickstreamDatabase (consumes this table)
 * ============================================================
 */
public class ActionWeightTable {

    /** Flat array: weights[actionId] = weight. Index 0 unused. */
    private double[] weights;

    /** Maximum action ID seen in the weight file. */
    private int maxActionId;

    /**
     * Loads a weight file and builds the internal lookup array.
     *
     * If the file does not exist or is empty, falls back to unweighted mode
     * (all weights = 1.0).
     *
     * @param filePath  Absolute or relative path to the weight file.
     * @throws IOException              on I/O errors during reading.
     */
    public void load(String filePath) throws IOException {
        File f = new File(filePath);
        if (filePath == null || filePath.isEmpty() || !f.exists() || !f.isFile()) {
            System.out.println("[INFO] Weight file not found or not provided. Running in STANDARD mode (all weights = 1.0).");
            this.weights = new double[0];
            return;
        }

        // --- First pass: find maxActionId to size the array ---
        int localMax = 0;
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new FileInputStream(f)))) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                // Skip comment and empty lines
                if (line.isEmpty() || line.startsWith("#")) continue;
                String[] parts = line.split("\\s+");
                if (parts.length >= 2) {
                    int id = Integer.parseInt(parts[0]);
                    if (id > localMax) localMax = id;
                }
            }
        }

        this.maxActionId = localMax;
        // Allocate with +1 so that actionId is a direct index
        this.weights = new double[maxActionId + 1];

        // --- Second pass: populate weights ---
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new FileInputStream(f)))) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty() || line.startsWith("#")) continue;
                String[] parts = line.split("\\s+");
                if (parts.length >= 2) {
                    int id      = Integer.parseInt(parts[0]);
                    double w    = Double.parseDouble(parts[1]);
                    weights[id] = w;
                }
            }
        }

        System.out.println("[ActionWeightTable] Loaded " + countEntries()
                + " action weights from: " + filePath);
    }

    /**
     * Returns the weight for a given action ID.
     * Returns 0.0 if the actionId exceeds the table size (treated as absent).
     *
     * @param actionId The action/item identifier.
     * @return The weight value, or 0.0 if not defined.
     */
    public double getWeight(int actionId) {
        if (weights.length == 0) return 1.0;
        if (actionId < 0 || actionId >= weights.length) return 0.0;
        return weights[actionId];
    }

    /** @return The maximum action ID registered in the table. */
    public int getMaxActionId() {
        return maxActionId;
    }

    /** @return The raw weight array (direct access, no copy). */
    public double[] getWeightsArray() {
        return weights;
    }

    /** Counts non-zero entries for logging. */
    private int countEntries() {
        int count = 0;
        for (double w : weights) if (w != 0.0) count++;
        return count;
    }
}
