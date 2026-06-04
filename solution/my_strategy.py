"""Machine Learning Guided Placement Strategy.
Uses a RandomForestRegressor trained offline to predict the number of reshuffles
for each candidate placement. It selects the exact slot that minimizes predicted reshuffles.
"""

import os
import pickle
from datetime import datetime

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
    if iso_str.endswith('Z'):
        iso_str = iso_str[:-1] + '+00:00'
    return datetime.fromisoformat(iso_str)


class MyStrategy(PlacementStrategy):
    """Predictive Machine Learning Strategy."""

    def __init__(self):
        self.model = None

    def initialize(self, yard_layout: dict, initial_state: dict) -> None:
        """Load the trained ML model."""
        model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Please run train_model.py first.")
        
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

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
                top_weight_diff = t_weight - c_weight
                
                same_vessel = 1 if top_cont.vessel_id == event.vessel_id else 0
                same_port = 1 if top_cont.port_of_discharge == event.port_of_discharge else 0

        return [h, block_util, top_time_diff, top_weight_diff, same_vessel, same_port]

    def place_container(self, yard_state: YardState, event: Event) -> Position:
        """Generate features for all valid slots and ask ML model for expected reshuffles."""
        valid_positions = []
        
        # Build list of all valid slots
        for block_name, bi in yard_state.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard_state.get_stack_height(block_name, bay, row)
                    if h < bi.tiers:
                        valid_positions.append(Position(block_name, bay, row, h + 1))
        
        if not valid_positions:
            first_block = list(yard_state.blocks.keys())[0]
            return Position(first_block, 1, 1, 999) # Yard is full fallback

        best_pos = valid_positions[0]
        min_predicted_reshuffles = float('inf')

        # Limit to the deepest empty slot to avoid too much fragmentation computation
        # But we evaluate all mostly-occupied slots
        # For performance, we evaluate all possible candidate slots:
        features_list = []
        pos_list = []
        
        for pos in valid_positions:
            # Simple heuristic: don't evaluate high up unless needed, but 
            # our model actually captures height. Let's send them all!
            feat = self._extract_features(yard_state, event, pos)
            features_list.append(feat)
            pos_list.append(pos)
            
        # Batch Predict!
        predictions = self.model.predict(features_list)
        
        # Find best
        best_idx = 0
        best_pred = predictions[0]
        
        for i, pred in enumerate(predictions):
            # Prefer lower tier as tie-breaker (less fragmentation)
            if pred < best_pred or (pred == best_pred and pos_list[i].tier < pos_list[best_idx].tier):
                best_pred = pred
                best_idx = i

        return pos_list[best_idx]
