import Board from './Board.js';
import TileSpawner from './TileSpawner.js';
import MoveLogic from './MoveLogic.js';
import GameState from './GameState.js';

export default class GameEngine {
    constructor() {
        this.board = new Board();
        this.state = new GameState();
        this.history = [];
        this.setupInitialBoard();
    }

    setupInitialBoard() {
        TileSpawner.spawn(this.board);
        TileSpawner.spawn(this.board);
        this._updateHighestTile();
    }

    move(direction) {
        if (this.state.isGameOver) return false;

        const { board: newBoard, score: scoreIncrement, moved } = MoveLogic.slide(this.board, direction);

        if (moved) {
            this.history.push({
                board: this.board.clone(),
                state: this.state.clone()
            });

            this.board = newBoard;
            this.state.score += scoreIncrement;
            
            TileSpawner.spawn(this.board);
            
            this._updateHighestTile();
            this._checkGameOver();
            return true;
        }

        return false;
    }

    undo() {
        if (this.history.length > 0) {
            const previous = this.history.pop();
            this.board = previous.board;
            this.state = previous.state;
            return true;
        }
        return false;
    }

    getBoard() {
        return this.board.grid;
    }

    getScore() {
        return this.state.score;
    }

    isGameOver() {
        return this.state.isGameOver;
    }

    hasWon() {
        return this.state.hasWon;
    }

    clone() {
        const engine = new GameEngine();
        engine.board = this.board.clone();
        engine.state = this.state.clone();
        return engine;
    }

    _updateHighestTile() {
        const max = this.board.getHighestTile();
        if (max > this.state.highestTile) {
            this.state.highestTile = max;
        }
        if (this.state.highestTile >= 2048) {
            this.state.hasWon = true;
        }
    }

    _checkGameOver() {
        if (this.board.getEmptyCells().length > 0) return;

        // Check if any move is possible
        const directions = ['UP', 'DOWN', 'LEFT', 'RIGHT'];
        for (const dir of directions) {
            const { moved } = MoveLogic.slide(this.board, dir);
            if (moved) return;
        }

        this.state.isGameOver = true;
    }
}
