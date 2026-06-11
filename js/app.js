import GameEngine from './engine/GameEngine.js';
import ExpectimaxAI from './ai/ExpectimaxAI.js';
import HeuristicAI from './ai/HeuristicAI.js';
import Renderer from './ui/Renderer.js';
import TrainingWorker from './training/TrainingWorker.js';

document.addEventListener('DOMContentLoaded', () => {
    let engine = new GameEngine();

    // Legacy AI instances (kept for comparison)
    const expectimaxAI = new ExpectimaxAI(4);
    const heuristicAI = new HeuristicAI();

    // DQN Training System
    const trainingWorker = new TrainingWorker();
    const dqnAgent = trainingWorker.getAgent();

    const tileContainer = document.getElementById('tile-container');
    const scoreEl = document.getElementById('score');
    const bestScoreEl = document.getElementById('best-score');
    const renderer = new Renderer(tileContainer, scoreEl, bestScoreEl);

    // Stats
    let stats = JSON.parse(localStorage.getItem('2048_stats')) || {
        games: 0, highestTile: 0, bestScore: 0
    };

    function updateStatsUI() {
        document.getElementById('stat-games').textContent = stats.games;
        document.getElementById('stat-highest-tile').textContent = stats.highestTile;
        document.getElementById('best-score').textContent = stats.bestScore;
    }

    let aiEnabled = false;
    let autoplayEnabled = false;
    let autoplayTimeout = null;

    // Current AI mode
    function getCurrentAIMode() {
        const selector = document.getElementById('ai-mode');
        return selector ? selector.value : 'dqn';
    }

    function saveStats() {
        let changed = false;
        if (engine.state.highestTile > stats.highestTile) {
            stats.highestTile = engine.state.highestTile;
            changed = true;
        }
        if (engine.state.score > stats.bestScore) {
            stats.bestScore = engine.state.score;
            changed = true;
        }
        if (changed) {
            localStorage.setItem('2048_stats', JSON.stringify(stats));
            updateStatsUI();
        }
    }

    function render() {
        renderer.renderBoard(engine.getBoard());
        renderer.updateScore(engine.getScore());
        saveStats();

        if (engine.isGameOver()) {
            stats.games++;
            localStorage.setItem('2048_stats', JSON.stringify(stats));
            updateStatsUI();
            renderer.showGameOver();
            stopAutoplay();
        }

        if (aiEnabled && !engine.isGameOver()) {
            provideAIAssistance();
        }
    }

    function provideAIAssistance() {
        const mode = getCurrentAIMode();
        let suggestion;

        switch (mode) {
            case 'dqn':
                suggestion = dqnAgent.getBestMove(engine.board);
                break;
            case 'expectimax':
                suggestion = expectimaxAI.getBestMove(engine.board);
                break;
            case 'heuristic':
                suggestion = heuristicAI.getBestMove(engine.board);
                break;
            default:
                suggestion = dqnAgent.getBestMove(engine.board);
        }

        document.getElementById('ai-direction').textContent = suggestion.move ? suggestion.move : '-';
        document.getElementById('ai-confidence').textContent = `Confidence: ${suggestion.confidence}%`;

        const reasonsList = document.getElementById('ai-reason-list');
        reasonsList.innerHTML = '';
        suggestion.reasons.forEach(r => {
            const li = document.createElement('li');
            li.textContent = r;
            reasonsList.appendChild(li);
        });

        return suggestion.move;
    }

    function move(dir) {
        if (engine.move(dir)) {
            render();
        }
    }

    // Input Handling
    window.addEventListener('keydown', (e) => {
        if (autoplayEnabled) return;

        switch (e.key) {
            case 'ArrowUp': case 'w': case 'W': move('UP'); e.preventDefault(); break;
            case 'ArrowDown': case 's': case 'S': move('DOWN'); e.preventDefault(); break;
            case 'ArrowLeft': case 'a': case 'A': move('LEFT'); e.preventDefault(); break;
            case 'ArrowRight': case 'd': case 'D': move('RIGHT'); e.preventDefault(); break;
        }
    }, { passive: false });

    // Touch Support
    let touchStartX = 0;
    let touchStartY = 0;

    const boardEl = document.getElementById('game-board');
    boardEl.addEventListener('touchstart', e => {
        touchStartX = e.changedTouches[0].screenX;
        touchStartY = e.changedTouches[0].screenY;
    }, {passive: true});

    boardEl.addEventListener('touchend', e => {
        if (autoplayEnabled) return;

        const touchEndX = e.changedTouches[0].screenX;
        const touchEndY = e.changedTouches[0].screenY;

        const dx = touchEndX - touchStartX;
        const dy = touchEndY - touchStartY;

        if (Math.abs(dx) > Math.abs(dy)) {
            if (dx > 30) move('RIGHT');
            else if (dx < -30) move('LEFT');
        } else {
            if (dy > 30) move('DOWN');
            else if (dy < -30) move('UP');
        }
    }, {passive: true});

    // Buttons
    document.getElementById('btn-restart').addEventListener('click', () => {
        engine = new GameEngine();
        renderer.tiles = [];
        renderer.hideMessage();
        render();
    });

    document.getElementById('btn-retry').addEventListener('click', () => {
        document.getElementById('btn-restart').click();
    });

    document.getElementById('btn-undo').addEventListener('click', () => {
        if (engine.undo()) {
            renderer.hideMessage();
            render();
        }
    });

    document.getElementById('btn-toggle-ai').addEventListener('click', (e) => {
        aiEnabled = !aiEnabled;
        e.target.textContent = `AI: ${aiEnabled ? 'ON' : 'OFF'}`;
        const panel = document.getElementById('ai-panel');
        panel.style.display = aiEnabled ? 'block' : 'none';
        if (aiEnabled) {
            provideAIAssistance();
        }
    });

    function playNextMove() {
        if (!autoplayEnabled) return;
        const best = provideAIAssistance();
        if (best) {
            move(best);
            const speed = parseInt(document.getElementById('ai-speed').value) || 250;
            autoplayTimeout = setTimeout(playNextMove, speed);
        } else {
            stopAutoplay();
        }
    }

    document.getElementById('btn-autoplay').addEventListener('click', (e) => {
        autoplayEnabled = !autoplayEnabled;
        e.target.textContent = `Autoplay: ${autoplayEnabled ? 'ON' : 'OFF'}`;
        if (autoplayEnabled) {
            if (!aiEnabled) document.getElementById('btn-toggle-ai').click();
            playNextMove();
        } else {
            stopAutoplay();
        }
    });

    function stopAutoplay() {
        autoplayEnabled = false;
        document.getElementById('btn-autoplay').textContent = 'Autoplay: OFF';
        if (autoplayTimeout) clearTimeout(autoplayTimeout);
    }

    updateStatsUI();
    render();
});
