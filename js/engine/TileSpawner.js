export default class TileSpawner {
    static spawn(board) {
        const emptyCells = board.getEmptyCells();
        if (emptyCells.length === 0) return null;

        const randomIndex = Math.floor(Math.random() * emptyCells.length);
        const cell = emptyCells[randomIndex];
        // 90% chance of 2, 10% chance of 4
        const value = Math.random() < 0.9 ? 2 : 4;
        
        board.set(cell.r, cell.c, value);
        return { r: cell.r, c: cell.c, value };
    }
}
