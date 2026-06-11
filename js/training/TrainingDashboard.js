// ============================================================
// Training Dashboard
// Live UI for monitoring DQN training metrics in real-time.
// ============================================================

export default class TrainingDashboard {
    constructor(containerId = 'training-dashboard') {
        this.container = document.getElementById(containerId);
        if (!this.container) return;

        this._buildUI();
        this._chartData = {
            scores: [],
            losses: [],
            epsilons: [],
            labels: []
        };
    }

    _buildUI() {
        this.container.innerHTML = `
            <div class="dashboard-header">
                <h3>🧠 DQN Training Dashboard</h3>
                <div class="dashboard-controls">
                    <button class="btn btn-sm" id="btn-start-training">▶ Start Training</button>
                    <button class="btn btn-sm" id="btn-pause-training" disabled>⏸ Pause</button>
                    <button class="btn btn-sm" id="btn-stop-training" disabled>⏹ Stop</button>
                    <button class="btn btn-sm" id="btn-save-model">💾 Save</button>
                    <button class="btn btn-sm" id="btn-load-model">📂 Load</button>
                    <button class="btn btn-sm" id="btn-export-model">📤 Export</button>
                    <button class="btn btn-sm" id="btn-evaluate">📊 Evaluate</button>
                </div>
                <div class="training-config">
                    <label>Episodes: <input type="number" id="training-episodes" value="10000" min="100" step="1000"></label>
                </div>
            </div>

            <div class="dashboard-grid">
                <div class="metric-card">
                    <span class="metric-label">Episode</span>
                    <span class="metric-value" id="metric-episode">0</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Score</span>
                    <span class="metric-value" id="metric-score">0</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Avg Score (100)</span>
                    <span class="metric-value" id="metric-avg-score">0</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Best Score</span>
                    <span class="metric-value" id="metric-best-score">0</span>
                </div>
                <div class="metric-card highlight">
                    <span class="metric-label">Highest Tile</span>
                    <span class="metric-value" id="metric-highest-tile">0</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Epsilon</span>
                    <span class="metric-value" id="metric-epsilon">1.0000</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Loss</span>
                    <span class="metric-value" id="metric-loss">0</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Memory</span>
                    <span class="metric-value" id="metric-memory">0</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Speed</span>
                    <span class="metric-value" id="metric-speed">0 g/s</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Backend</span>
                    <span class="metric-value" id="metric-backend">-</span>
                </div>
            </div>

            <div class="chart-area">
                <div class="chart-box">
                    <h4>Score History</h4>
                    <canvas id="chart-scores" width="400" height="150"></canvas>
                </div>
                <div class="chart-box">
                    <h4>Loss History</h4>
                    <canvas id="chart-loss" width="400" height="150"></canvas>
                </div>
            </div>

            <div class="tile-distribution" id="tile-distribution">
                <h4>Max Tile Distribution</h4>
                <div class="dist-bars" id="dist-bars"></div>
            </div>

            <div class="eval-results" id="eval-results" style="display:none">
                <h4>📊 Evaluation Results</h4>
                <div id="eval-content"></div>
            </div>

            <div class="training-log">
                <h4>Training Log</h4>
                <div class="log-area" id="training-log"></div>
            </div>
        `;
    }

    // ========================================================
    // UPDATE METRICS
    // ========================================================
    updateStats(stats) {
        this._setText('metric-episode', stats.episode);
        this._setText('metric-score', stats.currentScore);
        this._setText('metric-avg-score', stats.avgScore);
        this._setText('metric-best-score', stats.bestScore);
        this._setText('metric-highest-tile', stats.highestTileEver);
        this._setText('metric-epsilon', stats.epsilon.toFixed(4));
        this._setText('metric-loss', stats.loss.toFixed(6));
        this._setText('metric-memory', stats.memorySize.toLocaleString());
        this._setText('metric-speed', `${stats.gamesPerSecond} g/s`);

        // Update charts every 10 episodes
        if (stats.episode % 10 === 0) {
            this._chartData.scores.push(stats.avgScore);
            this._chartData.losses.push(stats.loss);
            this._chartData.labels.push(stats.episode);

            // Keep last 500 points
            if (this._chartData.scores.length > 500) {
                this._chartData.scores.shift();
                this._chartData.losses.shift();
                this._chartData.labels.shift();
            }

            this._drawChart('chart-scores', this._chartData.scores, '#4ecdc4');
            this._drawChart('chart-loss', this._chartData.losses, '#ff6b6b');
        }

        // Update tile distribution every 50 episodes
        if (stats.episode % 50 === 0 && stats.tileDistribution) {
            this._drawDistribution(stats.tileDistribution, stats.episode);
        }
    }

    // ========================================================
    // SIMPLE CANVAS CHART RENDERER
    // ========================================================
    _drawChart(canvasId, data, color) {
        const canvas = document.getElementById(canvasId);
        if (!canvas || data.length < 2) return;

        const ctx = canvas.getContext('2d');
        const w = canvas.width;
        const h = canvas.height;
        const padding = 10;

        ctx.clearRect(0, 0, w, h);

        const max = Math.max(...data) || 1;
        const min = Math.min(...data);
        const range = max - min || 1;

        // Grid lines
        ctx.strokeStyle = 'rgba(255,255,255,0.1)';
        ctx.lineWidth = 1;
        for (let i = 0; i < 4; i++) {
            const y = padding + (i / 3) * (h - 2 * padding);
            ctx.beginPath();
            ctx.moveTo(padding, y);
            ctx.lineTo(w - padding, y);
            ctx.stroke();
        }

        // Data line
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;

        for (let i = 0; i < data.length; i++) {
            const x = padding + (i / (data.length - 1)) * (w - 2 * padding);
            const y = h - padding - ((data[i] - min) / range) * (h - 2 * padding);

            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();

        // Labels
        ctx.fillStyle = 'rgba(255,255,255,0.5)';
        ctx.font = '10px Inter, sans-serif';
        ctx.fillText(max.toFixed(1), padding, padding + 10);
        ctx.fillText(min.toFixed(1), padding, h - padding);
    }

    // ========================================================
    // TILE DISTRIBUTION BAR CHART
    // ========================================================
    _drawDistribution(dist, totalEpisodes) {
        const container = document.getElementById('dist-bars');
        if (!container) return;

        const tiles = Object.keys(dist).map(Number).sort((a, b) => a - b);
        const maxCount = Math.max(...Object.values(dist));

        container.innerHTML = tiles.map(tile => {
            const count = dist[tile];
            const pct = ((count / totalEpisodes) * 100).toFixed(1);
            const barWidth = Math.max(2, (count / maxCount) * 100);
            return `
                <div class="dist-row">
                    <span class="dist-label">${tile}</span>
                    <div class="dist-bar-bg">
                        <div class="dist-bar" style="width:${barWidth}%"></div>
                    </div>
                    <span class="dist-pct">${pct}%</span>
                </div>
            `;
        }).join('');
    }

    // ========================================================
    // SHOW EVALUATION RESULTS
    // ========================================================
    showEvalResults(results) {
        const el = document.getElementById('eval-results');
        const content = document.getElementById('eval-content');
        if (!el || !content) return;

        el.style.display = 'block';
        content.innerHTML = `
            <div class="eval-grid">
                <div><strong>Games:</strong> ${results.scores.length}</div>
                <div><strong>Avg Score:</strong> ${results.avgScore}</div>
                <div><strong>Best Score:</strong> ${results.bestScore}</div>
                <div><strong>Highest Tile:</strong> ${results.highestTile}</div>
            </div>
            <div class="eval-distribution">
                ${Object.entries(results.tileDistribution)
                    .sort(([a], [b]) => Number(a) - Number(b))
                    .map(([tile, count]) =>
                        `<span class="eval-chip">${tile}: ${count}x</span>`
                    ).join('')}
            </div>
        `;
    }

    // ========================================================
    // LOG
    // ========================================================
    log(message) {
        const logArea = document.getElementById('training-log');
        if (!logArea) return;

        const entry = document.createElement('div');
        entry.className = 'log-entry';
        const time = new Date().toLocaleTimeString();
        entry.textContent = `[${time}] ${message}`;
        logArea.prepend(entry);

        // Keep last 50 log entries
        while (logArea.children.length > 50) {
            logArea.removeChild(logArea.lastChild);
        }
    }

    // ========================================================
    // BUTTON STATE
    // ========================================================
    setTrainingState(isRunning) {
        const startBtn = document.getElementById('btn-start-training');
        const pauseBtn = document.getElementById('btn-pause-training');
        const stopBtn = document.getElementById('btn-stop-training');

        if (startBtn) startBtn.disabled = isRunning;
        if (pauseBtn) pauseBtn.disabled = !isRunning;
        if (stopBtn) stopBtn.disabled = !isRunning;
    }

    setBackend(name) {
        this._setText('metric-backend', name);
    }

    // ========================================================
    // HELPERS
    // ========================================================
    _setText(id, value) {
        const el = document.getElementById(id);
        if (el) el.textContent = value;
    }
}
