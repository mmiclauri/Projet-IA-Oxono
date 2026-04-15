# Commands

- Opens the GUI so you can play as Player 0 against your agent.
	`python visual_manager.py -p0 human -p1 agent.py`

- Opens the GUI and lets both agents play at normal speed.
	`python visual_manager.py -p0 agent.py -p1 random_agent.py`

- Opens the GUI and waits 1 second between turns so you can watch moves clearly.
	`python visual_manager.py -p0 agent.py -p1 random_agent.py --delay 1`

- Runs 1 non-visual game and prints who won.
	`python manager.py -n 1 -p0 agent.py -p1 random_agent.py`

- Runs 50 non-visual games and prints aggregate win/draw stats.
	`python manager.py -n 50 -p0 agent.py -p1 random_agent.py`

- Runs one fast non-visual game, prints winner/turns summary, and saves full move log.
	`python simulator.py --mode summary --p0 agent.py --p1 random_agent.py --time 300 --log logs/run1.txt`

- Runs one non-visual game in terminal and prints each move in real time with delay.
	`python simulator.py --mode realtime --p0 agent.py --p1 random_agent.py --time 300 --delay 1`

- Replays a saved log file in a GUI window.
	`python replayer.py logs/run1.txt`
