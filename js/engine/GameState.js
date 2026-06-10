export default class GameState {
    constructor() {
        this.score = 0;
        this.isGameOver = false;
        this.hasWon = false;
        this.highestTile = 0;
    }
    
    clone() {
        const gs = new GameState();
        gs.score = this.score;
        gs.isGameOver = this.isGameOver;
        gs.hasWon = this.hasWon;
        gs.highestTile = this.highestTile;
        return gs;
    }
}
