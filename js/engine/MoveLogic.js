export default class MoveLogic {
    // Returns { board, score, moved }
    static slide(board, direction) {
        const newBoard = board.clone();
        let score = 0;
        let moved = false;

        // Simplify sliding by rotating the board, sliding left, then rotating back
        let rotations = 0;
        if (direction === 'UP') rotations = 3;
        else if (direction === 'RIGHT') rotations = 2;
        else if (direction === 'DOWN') rotations = 1;
        // LEFT is 0

        for (let i = 0; i < rotations; i++) {
            this._rotateLeft(newBoard);
        }

        for (let r = 0; r < 4; r++) {
            const row = newBoard.grid[r];
            const { newRow, scoreIncrement, rowMoved } = this._slideRow(row);
            newBoard.grid[r] = newRow;
            score += scoreIncrement;
            if (rowMoved) moved = true;
        }

        // Rotate back
        for (let i = 0; i < (4 - rotations) % 4; i++) {
            this._rotateLeft(newBoard);
        }

        return { board: newBoard, score, moved };
    }

    static _rotateLeft(board) {
        const newGrid = [
            [0,0,0,0],
            [0,0,0,0],
            [0,0,0,0],
            [0,0,0,0]
        ];
        for(let r=0; r<4; r++) {
            for(let c=0; c<4; c++) {
                newGrid[3-c][r] = board.grid[r][c];
            }
        }
        board.grid = newGrid;
    }

    static _slideRow(row) {
        let original = [...row];
        let newRow = row.filter(val => val !== 0);
        let scoreIncrement = 0;

        for (let i = 0; i < newRow.length - 1; i++) {
            if (newRow[i] !== 0 && newRow[i] === newRow[i + 1]) {
                newRow[i] *= 2;
                scoreIncrement += newRow[i];
                newRow.splice(i + 1, 1);
            }
        }

        while (newRow.length < 4) {
            newRow.push(0);
        }

        let rowMoved = false;
        for(let i=0; i<4; i++) {
            if(original[i] !== newRow[i]) rowMoved = true;
        }

        return { newRow, scoreIncrement, rowMoved };
    }
}
