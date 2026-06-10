export default class BoardEvaluator {
    static evaluate(board) {
        const emptyCells = board.getEmptyCells().length;
        const highestTile = board.getHighestTile();
        
        let score = 0;

        // 1. Empty cells reward
        score += emptyCells * 270;

        // 2. Monotonicity and Smoothness
        let smoothness = 0;
        let monotonicity = 0;

        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                if (board.grid[r][c] !== 0) {
                    const val = Math.log2(board.grid[r][c]);
                    
                    // Smoothness (compare with right and down)
                    if (c < 3 && board.grid[r][c+1] !== 0) {
                        smoothness -= Math.abs(val - Math.log2(board.grid[r][c+1]));
                    }
                    if (r < 3 && board.grid[r+1][c] !== 0) {
                        smoothness -= Math.abs(val - Math.log2(board.grid[r+1][c]));
                    }
                }
            }
        }
        score += smoothness * 10;

        // Monotonicity logic
        const totals = [0, 0, 0, 0]; // left/right, up/down
        for (let r = 0; r < 4; r++) {
            let current = 0;
            let next = current + 1;
            while(next < 4) {
                while(next < 4 && board.grid[r][next] === 0) next++;
                if (next >= 4) break;
                const currentVal = board.grid[r][current] !== 0 ? Math.log2(board.grid[r][current]) : 0;
                const nextVal = board.grid[r][next] !== 0 ? Math.log2(board.grid[r][next]) : 0;
                if (currentVal > nextVal) totals[0] += nextVal - currentVal;
                else if (nextVal > currentVal) totals[1] += currentVal - nextVal;
                current = next;
                next++;
            }
        }
        for (let c = 0; c < 4; c++) {
            let current = 0;
            let next = current + 1;
            while(next < 4) {
                while(next < 4 && board.grid[next][c] === 0) next++;
                if (next >= 4) break;
                const currentVal = board.grid[current][c] !== 0 ? Math.log2(board.grid[current][c]) : 0;
                const nextVal = board.grid[next][c] !== 0 ? Math.log2(board.grid[next][c]) : 0;
                if (currentVal > nextVal) totals[2] += nextVal - currentVal;
                else if (nextVal > currentVal) totals[3] += currentVal - nextVal;
                current = next;
                next++;
            }
        }
        monotonicity += Math.max(totals[0], totals[1]) + Math.max(totals[2], totals[3]);
        score += monotonicity * 40;

        // 3. Highest tile in corner
        if (board.grid[0][0] === highestTile || board.grid[0][3] === highestTile || 
            board.grid[3][0] === highestTile || board.grid[3][3] === highestTile) {
            score += highestTile;
        }

        // 4. Merge opportunities (adjacent equal tiles)
        let mergeOpportunities = 0;
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                if (board.grid[r][c] !== 0) {
                    if (c < 3 && board.grid[r][c] === board.grid[r][c+1]) mergeOpportunities++;
                    if (r < 3 && board.grid[r][c] === board.grid[r+1][c]) mergeOpportunities++;
                }
            }
        }
        score += mergeOpportunities * 20;

        return score;
    }
}
