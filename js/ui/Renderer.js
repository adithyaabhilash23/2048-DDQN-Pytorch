import AnimationManager from './AnimationManager.js';

export default class Renderer {
    constructor(tileContainer, scoreEl, bestScoreEl) {
        this.tileContainer = tileContainer;
        this.scoreEl = scoreEl;
        this.bestScoreEl = bestScoreEl;
        this.tiles = []; // Track active DOM elements for smooth updates
    }

    renderBoard(boardData) {
        const availableDOM = [...this.tiles];
        const newTiles = [];
        
        this.tileContainer.innerHTML = '';

        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                const val = boardData[r][c];
                if (val !== 0) {
                    const existingIdx = availableDOM.findIndex(t => t.val === val);
                    
                    let tileObj;
                    if (existingIdx !== -1) {
                        tileObj = availableDOM.splice(existingIdx, 1)[0];
                        tileObj.element.className = `tile pos-${r}-${c}`;
                        // Remove appear animation for existing tiles
                        tileObj.element.querySelector('.tile-inner').style.animation = 'none';
                        tileObj.r = r;
                        tileObj.c = c;
                    } else {
                        const element = document.createElement('div');
                        element.className = `tile pos-${r}-${c}`;
                        
                        const inner = document.createElement('div');
                        inner.className = `tile-inner tile-${val}`;
                        if (val > 2048) inner.classList.add('tile-super');
                        inner.textContent = val;
                        
                        if (val > 4) {
                            AnimationManager.animateMerge(inner);
                        }
                        
                        element.appendChild(inner);
                        tileObj = { element, r, c, val };
                    }
                    
                    newTiles.push(tileObj);
                    this.tileContainer.appendChild(tileObj.element);
                }
            }
        }

        this.tiles = newTiles;
    }

    updateScore(score) {
        this.scoreEl.textContent = score;
    }

    updateBestScore(bestScore) {
        this.bestScoreEl.textContent = bestScore;
    }

    showGameOver() {
        const msg = document.getElementById('game-message');
        msg.classList.add('show');
        msg.classList.remove('win');
        document.getElementById('message-text').textContent = 'Game Over!';
    }
    
    showWin() {
        const msg = document.getElementById('game-message');
        msg.classList.add('show', 'win');
        document.getElementById('message-text').textContent = 'You Win!';
    }

    hideMessage() {
        const msg = document.getElementById('game-message');
        msg.classList.remove('show', 'win');
    }
}
