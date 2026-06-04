"""Runner script to generate the ML training data."""

import json
import os
import sys

# Ensure src is in path since we're in solution/
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "hiring_assignment_candidate_v2", "hiring_assignment_candidate_v2"))

from src.yard_state import YardState
from src.event_reader import read_events
from src.simulator import Simulator
from data_generator_strategy import DataGeneratorStrategy

def main():
    data_dir = r"c:\container-yard-placement\hiring_assignment_candidate_v2\hiring_assignment_candidate_v2\data\train"
    layout_path = r"c:\container-yard-placement\hiring_assignment_candidate_v2\hiring_assignment_candidate_v2\data\yard_layout.json"
    initial_state_path = os.path.join(data_dir, "initial_state.json")
    events_path = os.path.join(data_dir, "events.jsonl")

    # Load data
    print(f"Loading yard layout...")
    with open(layout_path) as f:
        yard_layout = json.load(f)

    print(f"Loading initial state...")
    with open(initial_state_path) as f:
        initial_state = json.load(f)

    print(f"Loading events...")
    events = read_events(events_path)

    # Initialize yard
    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    # Initialize strategy
    strategy = DataGeneratorStrategy()
    strategy.initialize(yard_layout, initial_state)

    # Run simulation
    print("Running simulation to generate data (this might take a minute)...")
    sim = Simulator(yard, strategy, verbose=False)
    sim.run(events)

    # Export dataset
    output_path = os.path.join(os.path.dirname(__file__), "training_data.csv")
    strategy.export_csv(output_path)

if __name__ == "__main__":
    main()
