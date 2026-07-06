# tasks.py
import os
import pandas as pd
import numpy as np
from datetime import datetime
from rq import Queue
from redis import Redis
from flask import current_app
import pandas as pd
import numpy as np

# Redis connection
redis_conn = Redis(host='localhost', port=6379, db=0)
queue = Queue(connection=redis_conn)

def process_training_data(dataset_id: int, filepath: str, user_id: int):
    """
    Background task for processing training data with progress updates.
    """
    from app import app
    from models import db as _db, DatasetUpload, Transaction
    import time
    
    with app.app_context():
        try:
            # Get dataset
            dataset = DatasetUpload.query.get(dataset_id)
            if not dataset:
                return {'status': 'failed', 'error': 'Dataset not found'}
            
            # Update status to processing
            dataset.status = 'processing'
            _db.session.commit()
            
            print(f"📊 Processing dataset {dataset_id}...")
            
            # Count total rows
            total_rows = sum(1 for _ in open(filepath)) - 1
            dataset.total_rows = total_rows
            _db.session.commit()
            
            processed_rows = 0
            chunk_size = 100000
            total_chunks = (total_rows + chunk_size - 1) // chunk_size
            
            for chunk_num, chunk in enumerate(pd.read_csv(filepath, chunksize=chunk_size), 1):
                # Clean and prepare data
                df = chunk.copy()
                
                # Convert datetime columns
                if 'trans_date_trans_time' in df.columns:
                    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'], errors='coerce')
                if 'dob' in df.columns:
                    df['dob'] = pd.to_datetime(df['dob'], errors='coerce')
                
                # Convert numeric columns
                for col in ['amt', 'lat', 'long', 'merch_lat', 'merch_long']:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
                
                for col in ['zip', 'city_pop', 'unix_time']:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype('Int64')
                
                # Replace NaN with None
                df = df.where(pd.notna(df), None)
                
                # Add constant columns
                df['dataset_id'] = dataset_id
                df['is_for_training'] = True
                if 'is_fraud' in df.columns:
                    df['is_fraud_actual'] = df['is_fraud'].fillna(0).astype(bool)
                    df = df.drop(columns=['is_fraud'])
                else:
                    df['is_fraud_actual'] = False
                
                # Bulk insert
                mappings = df.to_dict('records')
                _db.session.bulk_insert_mappings(Transaction, mappings)
                _db.session.commit()
                
                processed_rows += len(mappings)
                
                # Update progress
                dataset.processed_rows = processed_rows
                _db.session.commit()
                
                # Print progress
                progress = int((processed_rows / total_rows) * 100) if total_rows > 0 else 0
                if chunk_num % 5 == 0 or chunk_num == total_chunks:
                    print(f"   📊 Progress: {progress}% ({processed_rows:,}/{total_rows:,} rows)")
            
            # Update dataset as completed
            dataset.status = 'completed'
            dataset.processed_at = datetime.utcnow()
            _db.session.commit()
            
            # Delete the file after processing (optional)
            try:
                os.remove(filepath)
            except:
                pass
            
            print(f"✅ Dataset {dataset_id} complete! {processed_rows:,} rows inserted.")
            
            return {
                'status': 'completed',
                'rows': processed_rows,
                'dataset_id': dataset_id
            }
            
        except Exception as e:
            # Update dataset as failed
            dataset = DatasetUpload.query.get(dataset_id)
            if dataset:
                dataset.status = 'failed'
                _db.session.commit()
            
            print(f"❌ Dataset {dataset_id} failed: {str(e)}")
            import traceback
            traceback.print_exc()
            
            return {
                'status': 'failed',
                'error': str(e),
                'dataset_id': dataset_id
            }
def process_prediction_data(dataset_id: int, filepath: str, user_id: int, model_entry_id: int):
    """
    Background task for processing prediction data.
    Uses FraudDetectionPipeline for predictions.
    """
    from app import app
    from models import db as _db, DatasetUpload, Transaction, ModelVersion
    from services.fraud_detection_pipeline import FraudDetectionPipeline
    from datetime import datetime
    import pandas as pd
    import os
    from pathlib import Path
    
    with app.app_context():
        try:
            # Get dataset
            dataset = DatasetUpload.query.get(dataset_id)
            if not dataset:
                return {'status': 'failed', 'error': 'Dataset not found'}
            
            # Update status to processing
            dataset.status = 'processing'
            _db.session.commit()
            
            # Get model
            model_entry = ModelVersion.query.get(model_entry_id)
            if not model_entry:
                dataset.status = 'failed'
                _db.session.commit()
                return {'status': 'failed', 'error': 'Model not found'}
            
            # Initialize pipeline
            pipeline = FraudDetectionPipeline()
            
            # Load model using pipeline's loader - returns (model, metadata)
            model_path = Path(model_entry.model_path)
            model, metadata = pipeline.load_model_for_prediction(model_path)

            # Count total rows
            total_rows = sum(1 for _ in open(filepath)) - 1
            dataset.total_rows = total_rows
            _db.session.commit()
            
            processed_rows = 0
            fraud_count = 0
            chunk_size = 100000
            
            for chunk_num, chunk in enumerate(pd.read_csv(filepath, chunksize=chunk_size), 1):
                # Predict using pipeline's predict method - only need df, model, metadata
                result_df = pipeline.predict(
                    df=chunk,
                    model=model,
                    metadata=metadata
                )
                
                # Add dataset info
                result_df['dataset_id'] = dataset_id
                result_df['is_for_training'] = False
                
                # Store predictions
                chunk_fraud = int(result_df['is_fraud_predicted'].sum())
                fraud_count += chunk_fraud
                
                # Prepare for DB insertion
                df_storage = result_df.copy()
                
                # Remove original is_fraud if exists
                if 'is_fraud' in df_storage.columns:
                    df_storage = df_storage.drop(columns=['is_fraud'])
                
                # ============================================================
                # FIX: Convert datetime columns to proper datetime objects
                # ============================================================
                if 'trans_date_trans_time' in df_storage.columns:
                    df_storage['trans_date_trans_time'] = pd.to_datetime(
                        df_storage['trans_date_trans_time'], 
                        errors='coerce'
                    )
                
                if 'dob' in df_storage.columns:
                    df_storage['dob'] = pd.to_datetime(
                        df_storage['dob'], 
                        errors='coerce'
                    )
                
                # Convert numeric columns to proper types
                numeric_cols = ['amt', 'lat', 'long', 'merch_lat', 'merch_long', 
                               'city_pop', 'zip', 'unix_time', 'fraud_probability']
                for col in numeric_cols:
                    if col in df_storage.columns:
                        df_storage[col] = pd.to_numeric(df_storage[col], errors='coerce')
                
                # Replace NaN with None for DB
                df_storage = df_storage.where(pd.notna(df_storage), None)
                
                # Bulk insert
                mappings = df_storage.to_dict('records')
                _db.session.bulk_insert_mappings(Transaction, mappings)
                _db.session.commit()
                
                processed_rows += len(mappings)
                
                # Update progress
                dataset.processed_rows = processed_rows
                _db.session.commit()
                
                progress = int((processed_rows / total_rows) * 100) if total_rows > 0 else 0
                if chunk_num % 5 == 0 or chunk_num == (total_rows // chunk_size + 1):
                    print(f"   📊 Progress: {progress}% ({processed_rows:,}/{total_rows:,} rows, {chunk_fraud:,} fraud)")
            
            # Update dataset as completed
            dataset.status = 'completed'
            dataset.fraud_count = fraud_count
            dataset.processed_at = datetime.utcnow()
            _db.session.commit()
            
            # Delete the file after processing
            try:
                os.remove(filepath)
            except:
                pass
            
            print(f"✅ Dataset {dataset_id} complete! {processed_rows:,} rows, {fraud_count:,} fraud cases.")
            
            return {
                'status': 'completed',
                'rows': processed_rows,
                'fraud_count': fraud_count,
                'dataset_id': dataset_id
            }
            
        except Exception as e:
            dataset = DatasetUpload.query.get(dataset_id)
            if dataset:
                dataset.status = 'failed'
                _db.session.commit()
            
            print(f"❌ Dataset {dataset_id} failed: {str(e)}")
            import traceback
            traceback.print_exc()
            
            return {
                'status': 'failed',
                'error': str(e),
                'dataset_id': dataset_id
            }

def start_training_task(filepath, user_id):
    """Start a background training task and return job ID and dataset ID"""
    from app import app
    from models import db as _db, DatasetUpload
    
    with app.app_context():
        # Create dataset record
        dataset = DatasetUpload(
            user_id=user_id,
            file_name=os.path.basename(filepath),
            file_path=filepath,
            upload_type='training',
            total_rows=0,
            processed_rows=0,
            status='pending'
        )
        _db.session.add(dataset)
        _db.session.flush()
        _db.session.commit()
        dataset_id = dataset.id
    
    # Enqueue the task
    job = queue.enqueue(
        process_training_data,
        dataset_id,
        filepath,
        user_id,
        job_timeout=3600  # 1 hour timeout
    )
    
    return job.id, dataset_id

def start_prediction_task(filepath, user_id, model_id):
    """Start a background prediction task and return job ID and dataset ID"""
    from app import app
    from models import db as _db, DatasetUpload
    
    with app.app_context():
        # Create dataset record
        dataset = DatasetUpload(
            user_id=user_id,
            file_name=os.path.basename(filepath),
            file_path=filepath,
            upload_type='prediction',
            total_rows=0,
            processed_rows=0,
            status='pending'
        )
        _db.session.add(dataset)
        _db.session.flush()
        _db.session.commit()
        dataset_id = dataset.id
    
    # Enqueue the task
    job = queue.enqueue(
        process_prediction_data,
        dataset_id,
        filepath,
        user_id,
        model_id,
        job_timeout=3600  # 1 hour timeout
    )
    
    return job.id, dataset_id



# tasks.py - Add this new task
def process_training_job(dataset_id: int, date_start: str, date_end: str, 
                         parameters: dict, trained_by: str):
    """
    Background task for training model with progress updates.
    Uses the FraudDetectionPipeline for training and saves models.
    """
    from app import app
    from models import db as _db, DatasetUpload, ModelVersion, Transaction
    from rq import get_current_job
    import pandas as pd
    import json
    from datetime import datetime
    from pathlib import Path
    
    # Get current job for progress tracking
    job = get_current_job()
    
    def update_progress(progress, step):
        """Update job progress in Redis"""
        if job:
            job.meta['progress'] = progress
            job.meta['current_step'] = step
            job.save_meta()
            print(f"   📊 Progress: {progress}% - {step}")
    
    with app.app_context():
        try:
            # Get dataset
            dataset = DatasetUpload.query.get(dataset_id)
            if not dataset:
                return {'status': 'failed', 'error': 'Dataset not found'}
            
            if dataset.upload_type != 'training':
                return {'status': 'failed', 'error': 'Dataset is not a training dataset'}
            
            print(f"🔨 Starting training job for dataset: {dataset.file_name}")
            print(f"   Date Range: {date_start} to {date_end}")
            
            # Update status to training
            dataset.status = 'training'
            _db.session.commit()
            update_progress(0, 'Loading training data...')
            
            # ════════════════════════════════════════════════
            # STEP 1: Load training data in chunks
            # ════════════════════════════════════════════════
            start_date = pd.to_datetime(date_start)
            end_date = pd.to_datetime(date_end)
            
            chunk_size = 50000
            offset = 0
            all_data = []
            total_loaded = 0
            
            print("📊 Loading training data in chunks...")
            
            # Get total count first for progress
            total_count = Transaction.query.filter(
                Transaction.dataset_id == dataset_id,
                Transaction.trans_date_trans_time >= start_date,
                Transaction.trans_date_trans_time <= end_date
            ).count()
            
            print(f"   Total transactions to load: {total_count:,}")
            
            while True:
                chunk = Transaction.query.filter(
                    Transaction.dataset_id == dataset_id,
                    Transaction.trans_date_trans_time >= start_date,
                    Transaction.trans_date_trans_time <= end_date
                ).order_by(
                    Transaction.trans_date_trans_time
                ).limit(chunk_size).offset(offset).all()
                
                if not chunk:
                    break
                
                # Convert chunk to DataFrame
                data = []
                for t in chunk:
                    data.append({
                        'trans_date_trans_time': t.trans_date_trans_time,
                        'cc_num': t.cc_num,
                        'merchant': t.merchant,
                        'category': t.category,
                        'amt': t.amt,
                        'first': t.first,
                        'last': t.last,
                        'gender': t.gender,
                        'street': t.street,
                        'city': t.city,
                        'state': t.state,
                        'zip': t.zip,
                        'lat': t.lat,
                        'long': t.long,
                        'city_pop': t.city_pop,
                        'job': t.job,
                        'dob': t.dob,
                        'trans_num': t.trans_num,
                        'unix_time': t.unix_time,
                        'merch_lat': t.merch_lat,
                        'merch_long': t.merch_long,
                        'is_fraud': t.is_fraud_actual
                    })
                
                all_data.extend(data)
                total_loaded += len(chunk)
                offset += chunk_size
                
                # Update progress (0-30% for loading)
                load_progress = min(30, int((total_loaded / total_count) * 30) if total_count > 0 else 0)
                update_progress(load_progress, f'Loading data... {total_loaded:,} rows loaded')
                print(f"   Loaded {total_loaded:,} rows...")
            
            if not all_data:
                dataset.status = 'failed'
                _db.session.commit()
                update_progress(0, 'No data found')
                return {'status': 'failed', 'error': 'No training data found in date range'}
            
            full_df = pd.DataFrame(all_data)
            print(f"✅ Loaded {len(full_df):,} transactions for training")
            update_progress(30, f'Loaded {len(full_df):,} transactions')
            
            # ════════════════════════════════════════════════
            # STEP 2: Create folder structure
            # ════════════════════════════════════════════════
            from pathlib import Path
            
            # Generate range_id
            range_id = f"{date_start.replace('-', '')}_{date_end.replace('-', '')}"
            range_dir = Path("./models_storage") / range_id
            range_dir.mkdir(parents=True, exist_ok=True)
            
            # Get next version
            existing_versions = [d for d in range_dir.iterdir() if d.is_dir() and d.name.startswith('v')]
            version = len(existing_versions) + 1
            version_dir = range_dir / f"v{version}"
            version_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"📁 Saving to: {version_dir}")
            update_progress(35, f'Training model (v{version})...')
            
            # ════════════════════════════════════════════════
            # STEP 3: Train using pipeline
            # ════════════════════════════════════════════════
            from services.fraud_detection_pipeline import FraudDetectionPipeline
            
            pipeline = FraudDetectionPipeline()
            
            # Train using the pipeline
            result = pipeline.run_full_pipeline(
                df=full_df,
                model_dir=str(version_dir),
                dataset_id=dataset_id,
                dataset_name=dataset.file_name,
                trained_by=trained_by
            )
            
            # ════════════════════════════════════════════════
            # STEP 4: Load metadata from pipeline
            # ════════════════════════════════════════════════
            metadata_path = version_dir / "metadata.json"
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # Update metadata with range info
            metadata['model_id'] = f"{range_id}_v{version}"
            metadata['date_range'] = {
                'start': date_start,
                'end': date_end,
                'range_id': range_id
            }
            metadata['version'] = version
            
            # Save updated metadata
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"✅ Metadata updated at {metadata_path}")
            
            # ════════════════════════════════════════════════
            # STEP 5: Save to database
            # ════════════════════════════════════════════════
            update_progress(90, 'Saving model to database...')
            
            performance = result['performance']
            
            model_entry = ModelVersion(
                version=str(version),
                range_id=range_id,
                model_path=str(version_dir / "model.joblib"),
                metadata_path=str(metadata_path),
                threshold=result['best_threshold'],
                accuracy=performance.get('accuracy'),
                precision=performance.get('precision'),
                recall=performance.get('recall'),
                f1_score=performance.get('f1_score'),
                roc_auc=performance.get('roc_auc'),
                pr_auc=performance.get('pr_auc'),
                is_active=True,
                is_deployed=False,
                trained_by=trained_by or 'admin',
                training_samples=len(full_df),
                test_samples=int(len(full_df) * 0.3),
                training_dataset_ids=str(dataset_id)
            )
            _db.session.add(model_entry)
            
            # Update dataset status
            dataset.status = 'completed'
            _db.session.commit()
            
            update_progress(100, 'Training complete!')
            print(f"✅ Model trained successfully!")
            print(f"   Model: {result['model_name']}")
            print(f"   Version: v{version}")
            print(f"   F1 Score: {performance.get('f1_score', 'N/A'):.4f}")
            print(f"   PR-AUC: {performance.get('pr_auc', 'N/A'):.4f}")
            print(f"   Best Threshold: {result['best_threshold']:.6f}")
            
            return {
                'status': 'completed',
                'model_id': model_entry.id,
                'version': version,
                'range_id': range_id,
                'model_name': result['model_name'],
                'best_threshold': result['best_threshold'],
                'performance': performance,
                'dataset_id': dataset_id,
                'training_samples': len(full_df),
                'model_path': str(version_dir / "model.joblib")
            }
            
        except Exception as e:
            # Update dataset as failed
            dataset = DatasetUpload.query.get(dataset_id)
            if dataset:
                dataset.status = 'failed'
                _db.session.commit()
            
            print(f"❌ Training failed: {str(e)}")
            import traceback
            traceback.print_exc()
            
            update_progress(0, f'Failed: {str(e)}')
            
            return {
                'status': 'failed',
                'error': str(e),
                'dataset_id': dataset_id
            }

def start_training_job(dataset_id: int, date_start: str, date_end: str, 
                       parameters: dict, trained_by: str):
    """Start a background training job"""
    job = queue.enqueue(
        process_training_job,
        dataset_id,
        date_start,
        date_end,
        parameters,
        trained_by,
        job_timeout=7200  # 2 hour timeout
    )
    
    return job.id