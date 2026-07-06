"""
Model Service - Date-Range Based Model Management
Models are stored by date range with versions.
Bankers can choose which model to use via database tracking.
"""

import json
import joblib
from datetime import datetime
from pathlib import Path

class ModelService:
    """
    Service class for managing ML models organized by date range.
    Each model is stored as: models_storage/{date_range}/v{version}/
    """
    
    def __init__(self, models_dir="models_storage"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        self.index_file = self.models_dir / "index.json"
        
        if not self.index_file.exists():
            self._init_index()
    
    def _init_index(self):
        """Initialize the master index file"""
        index = {
            'models': {},
            'last_updated': datetime.now().isoformat()
        }
        with open(self.index_file, 'w') as f:
            json.dump(index, f, indent=2)
    
    def get_index(self):
        with open(self.index_file, 'r') as f:
            return json.load(f)
    
    # ============================================================
    # 4. LISTING MODELS
    # ============================================================
    
    def list_models(self, range_id=None):
        index = self.get_index()
        models = []
        
        for model_key, model_info in index['models'].items():
            if range_id and model_info['range_id'] != range_id:
                continue
            
            models.append({
                'model_id': model_key,
                'range_id': model_info['range_id'],
                'version': model_info['version'],
                'dataset_id': model_info.get('dataset_id'),
                'dataset_name': model_info.get('dataset_name'),
                'date_range': model_info['date_range'],
                'trained_at': model_info['trained_at'],
                'trained_by': model_info.get('trained_by', 'admin'),
                'performance': model_info['performance']
            })
        
        return sorted(models, key=lambda x: x['trained_at'], reverse=True)
    
    def list_date_ranges(self):
        index = self.get_index()
        ranges = {}
        
        for model_key, model_info in index['models'].items():
            range_id = model_info['range_id']
            if range_id not in ranges:
                ranges[range_id] = {
                    'range_id': range_id,
                    'date_range': model_info['date_range'],
                    'versions': []
                }
            ranges[range_id]['versions'].append({
                'version': model_info['version'],
                'trained_at': model_info['trained_at'],
                'performance': model_info['performance']
            })
        
        for range_id in ranges:
            ranges[range_id]['versions'] = sorted(
                ranges[range_id]['versions'],
                key=lambda x: x['version'],
                reverse=True
            )
        
        return list(ranges.values())
    
    def get_model_info(self, range_id, version):
        version_dir = self.models_dir / range_id / f"v{version}"
        metadata_path = version_dir / "metadata.json"
        
        if not metadata_path.exists():
            return None
        
        with open(metadata_path, 'r') as f:
            return json.load(f)
    
    # ============================================================
    # 5. LOADING MODELS
    # ============================================================
    
    def load_model(self, range_id, version, load_metadata=True):
        version_dir = self.models_dir / range_id / f"v{version}"
        model_path = version_dir / "model.joblib"
        
        if not model_path.exists():
            print(f"⚠️ Model not found: {model_path}")
            return None, None
        
        print(f"📂 Loading model: {range_id}_v{version}")
        model = joblib.load(model_path)
        
        metadata = None
        if load_metadata:
            metadata_path = version_dir / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
        
        return model, metadata
    
    
    def _remove_from_index(self, range_id, version=None):
        with open(self.index_file, 'r') as f:
            index = json.load(f)
        
        to_remove = []
        for model_key, model_info in index['models'].items():
            if model_info['range_id'] == range_id:
                if version is None or model_info['version'] == version:
                    to_remove.append(model_key)
        
        for key in to_remove:
            del index['models'][key]
        
        index['last_updated'] = datetime.now().isoformat()
        
        with open(self.index_file, 'w') as f:
            json.dump(index, f, indent=2)

# ============================================================
# CREATE INSTANCE FOR APP TO USE
# ============================================================

model_service = ModelService()
print(f"✅ Model Service initialized. Models stored in: {model_service.models_dir}")



