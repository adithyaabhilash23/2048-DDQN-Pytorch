export default class BoardEvaluator {

    static evaluate(board) {

        let score = 0;
        const emptyCells = board.getEmptyCells().length;
        const mergeScoreVal = this.mergeScore(board);

        // Heavy penalty for losing the game
        if (emptyCells === 0 && mergeScoreVal === 0) {
            return -1000000000;
        }

        score += emptyCells * 12000;
        score += this.cornerScore(board);
        score += this.snakeScore(board);
        score += this.smoothnessScore(board);
        score += this.monotonicityScore(board);
        score += mergeScoreVal;

        return score;
    }

    // ==========================================
    // EMPTY CELLS (MOST IMPORTANT)
    // ==========================================
    static emptyCellScore(board) {

        const empty = board.getEmptyCells().length;

        return empty * 12000;
    }

    // ==========================================
    // FORCE MAX TILE INTO BOTTOM RIGHT
    // ==========================================
    static cornerScore(board) {

        const highest = board.getHighestTile();

        if (board.grid[3][3] === highest) {
            return highest * 40;
        }

        return -(highest * 20);
    }

    // ==========================================
    // REVERSE SNAKE PATTERN
    // TARGET:
    //
    // 2      4      8      16
    // 256   128     64     32
    // 512  1024   2048   4096
    // 16384 8192 4096 32768
    // ==========================================
    static snakeScore(board) {

        const weights = [

            [16, 8, 4, 2],

            [32, 64, 128, 256],

            [4096, 2048, 1024, 512],

            [8192, 16384, 32768, 65536]

        ];

        let score = 0;

        for (let r = 0; r < 4; r++) {

            for (let c = 0; c < 4; c++) {

                score += board.grid[r][c] * weights[r][c];
            }
        }

        return score * 0.2;
    }

    // ==========================================
    // NEIGHBOR VALUES SHOULD BE SIMILAR
    // ==========================================
    static smoothnessScore(board) {

        let score = 0;

        for (let r = 0; r < 4; r++) {

            for (let c = 0; c < 4; c++) {

                if (board.grid[r][c] === 0) continue;

                const value = Math.log2(board.grid[r][c]);

                // Right neighbor
                if (c < 3 && board.grid[r][c + 1] !== 0) {

                    score -= Math.abs(
                        value -
                        Math.log2(board.grid[r][c + 1])
                    );
                }

                // Down neighbor
                if (r < 3 && board.grid[r + 1][c] !== 0) {

                    score -= Math.abs(
                        value -
                        Math.log2(board.grid[r + 1][c])
                    );
                }
            }
        }

        return score * 40;
    }

    // ==========================================
    // ENCOURAGE ORDERED VALUES
    // ==========================================
    static monotonicityScore(board) {

        let score = 0;

        // Rows
        for (let r = 0; r < 4; r++) {
            let increase = 0;
            let decrease = 0;
            for (let c = 0; c < 3; c++) {
                if (board.grid[r][c] <= board.grid[r][c + 1] && board.grid[r][c + 1] !== 0) increase += 100;
                if (board.grid[r][c] >= board.grid[r][c + 1] && board.grid[r][c] !== 0) decrease += 100;
            }
            score += Math.max(increase, decrease);
        }

        // Columns
        for (let c = 0; c < 4; c++) {
            let increase = 0;
            let decrease = 0;
            for (let r = 0; r < 3; r++) {
                if (board.grid[r][c] <= board.grid[r + 1][c] && board.grid[r + 1][c] !== 0) increase += 100;
                if (board.grid[r][c] >= board.grid[r + 1][c] && board.grid[r][c] !== 0) decrease += 100;
            }
            score += Math.max(increase, decrease);
        }

        return score;
    }

    // ==========================================
    // REWARD POSSIBLE MERGES
    // ==========================================
    static mergeScore(board) {

        let merges = 0;

        for (let r = 0; r < 4; r++) {

            for (let c = 0; c < 4; c++) {

                const value = board.grid[r][c];

                if (value === 0) continue;

                if (
                    c < 3 &&
                    value === board.grid[r][c + 1]
                ) {
                    merges++;
                }

                if (
                    r < 3 &&
                    value === board.grid[r + 1][c]
                ) {
                    merges++;
                }
            }
        }

        return merges * 3000;
    }
}