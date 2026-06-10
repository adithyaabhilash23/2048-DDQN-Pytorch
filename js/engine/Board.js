export default class Board {
    constructor(grid = null) {
        if (grid) {
            this.grid = grid.map(row => [...row]);
        } else {
            this.grid = [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0]
            ];
        }
    }

    clone() {
        return new Board(this.grid);
    }

    get(r, c) {
        return this.grid[r][c];
    }

    set(r, c, value) {
        this.grid[r][c] = value;
    }

    getEmptyCells() {
        const cells = [];
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                if (this.grid[r][c] === 0) {
                    cells.push({ r, c });
                }
            }
        }
        return cells;
    }

    getHighestTile() {
        let max = 0;
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                if (this.grid[r][c] > max) max = this.grid[r][c];
            }
        }
        return max;
    }
}
