#!/usr/bin/env python3
"""
watcher.py
Simple file-watcher to auto-run nba_pipeline.py when the input file is updated.
Usage:
    python watcher.py --input 2025_TEAM_STATS.xlsx --script nba_pipeline.py --outdir nba_predictor_output
This is a simple polling watcher (no external dependencies) that checks the file mtime every N seconds.
"""

import argparse, time, subprocess
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input','-i', required=True, help='Input Excel file to watch')
    parser.add_argument('--script','-s', default='nba_pipeline.py', help='Pipeline script to run when file changes')
    parser.add_argument('--interval','-t', type=int, default=30, help='Polling interval seconds')
    parser.add_argument('--outdir','-o', default='nba_predictor_output', help='Outdir passed to pipeline script')
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print('Input file not found:', input_path); return
    last_mtime = input_path.stat().st_mtime
    print('Watching', input_path, 'every', args.interval, 's. Running', args.script, 'on change.')
    while True:
        try:
            mtime = input_path.stat().st_mtime
            if mtime != last_mtime:
                print('Detected change at', time.ctime(mtime), '- running pipeline...')
                subprocess.run(['python', args.script, '--input', str(input_path), '--outdir', args.outdir], check=False)
                last_mtime = mtime
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print('Exiting watcher.')
            break

if __name__ == '__main__':
    main()
