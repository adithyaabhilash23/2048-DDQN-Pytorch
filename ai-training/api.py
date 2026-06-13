from flask import Flask, jsonify
from flask_cors import CORS
import json
import os
from config import Config

app = Flask(__name__)
CORS(app)

STATS_FILE = os.path.join(Config.STATS_DIR, 'training_stats.json')

@app.route('/stats', methods=['GET'])
def get_stats():
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, 'r') as f:
                data = json.load(f)
            return jsonify(data)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({"error": "Stats not found"}), 404

if __name__ == '__main__':
    print("Starting Dashboard API on http://localhost:5000")
    app.run(port=5000)
