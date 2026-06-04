"""Data generator strategy that creates a training dataset for the ML model."""

from datetime import datetime
import json
import os
import csv
import random

from src.models import Event, Position
from src.yard_state import YardState
from src.placement_interface import PlacementStrategy

WEIGHT_MAP = {
    "LIGHT": 1,
    "MEDIUM": 2,
    "HEAVY": 3
}

def parse_time(iso_str):
    if not iso_str:
        return datetime.min
    # Handle "Z" replacing it with "+00:00" for python 3.8+ compatibility
    if iso_str.endswith('Z'):
        iso_str = iso_str[:-1] + '+00:00'
    return datetime.fromisoformat(iso_str)

class DataGeneratorStrategy(PlacementStrategy):
    """Explores random placements to generate a rich dataset of (features, reshuffles)."""

    def __init__(self):
        self.container_features = {}
        self.dataset = []

    def initialize(self, yard_layout: dict, initial_state: dict) -> None:
        pass

    def place_container(self, yard_state: YardState, event: Event) -> Position:
        """Pick a mostly valid random slot and compute features for it."""
        valid_positions = []
        for block_name, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(block_name, bay, row)
                    if h < bi.tiers:
                        valid_positions.append(Position(block_name, bay, row, h + 1))
        
        if not valid_positions:
            first_block = list(yard_state.blocks.keys())[0]
            return Position(first_block, 1, 1, 999)
            
        # Pick a random slot to explore both good and bad placements
        # Bias slightly towards lowest stacks to keep yard playable
        valid_positions.sort(key=lambda p: p.tier)
        if random.random() < 0.7:
             pos = random.choice(valid_positions[:100]) # top 100 lowest
        else:
             pos = random.choice(valid_positions)

        # Compute features for the chosen position
        features = self._extract_features(yard_state, event, pos)
        
        # Save features by container ID
        self.container_features[event.container_id] = features
        
        return pos

    def _extract_features(self, yard_state: YardState, event: Event, pos: Position) -> list:
        h = pos.tier - 1
        block_occ, block_cap = yard_state.get_block_occupancy(pos.block)
        block_util = block_occ / max(1, block_cap)
        
        c_time = parse_time(event.departure_time)
        c_weight = WEIGHT_MAP.get(event.weight_class, 2)
        
        top_time_diff = 0.0
        top_weight_diff = 0
        same_vessel = 0
        same_port = 0
        
        if h > 0:
            top_cid = yard_state.get_container_at(pos.block, pos.bay, pos.row, h)
            top_cont = yard_state.get_container_info(top_cid)
            if top_cont:
                t_time = parse_time(top_cont.departure_time)
                # t_time - c_time > 0 means top leaves AFTER incoming (GOOD)
                top_time_diff = (t_time - c_time).total_seconds() / 3600.0
                
                t_weight = WEIGHT_MAP.get(top_cont.weight_class, 2)
                top_weight_diff = t_weight - c_weight # > 0 means top is heavier (GOOD)
                
                same_vessel = 1 if top_cont.vessel_id == event.vessel_id else 0
                same_port = 1 if top_cont.port_of_discharge == event.port_of_discharge else 0

        # Feature vector: [stack_height, block_util, top_time_diff_hours, top_weight_diff, same_vessel, same_port]
        return [h, block_util, top_time_diff, top_weight_diff, same_vessel, same_port]

    def on_container_retrieved(self, container_id: str, position: Position, reshuffles: int) -> None:
        """When container is retrieved, we now know how many reshuffles it caused!"""
        if container_id in self.container_features:
            features = self.container_features.pop(container_id)
            # Append target (reshuffles) to the row
            row = features + [reshuffles]
            self.dataset.append(row)

    def export_csv(self, filepath: str):
        print(f"Exporting {len(self.dataset)} rows to {filepath}")
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["stack_height", "block_util", "top_time_diff", "top_weight_diff", "same_vessel", "same_port", "reshuffles"])
            writer.writerows(self.dataset)

