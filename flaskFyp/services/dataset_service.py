import os
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List
from flask import current_app
from models import db, DatasetUpload, Transaction
from utils import save_uploaded_file
import time

class DatasetService:
    
    @staticmethod
    def upload_training_data(file, user_id: int) -> Dict[str, Any]:
        """
        Sequential training data upload - Optimized for SQLite.
        Reliable and fast without database locking issues.
        """
        print("\n" + "="*70)
        print("🚀 STARTING TRAINING DATA UPLOAD")
        print("="*70)
        
        try:
            # Validate
            if not file or file.filename == '':
                return {'success': False, 'message': 'No file provided'}
            
            if not file.filename.lower().endswith('.csv'):
                return {'success': False, 'message': 'Please upload a CSV file'}
            
            # Save file
            print("📁 Saving uploaded file...")
            filepath = save_uploaded_file(file, 'uploads/training')
            file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"   ✅ File saved: {filepath}")
            print(f"   📊 File size: {file_size_mb:.1f} MB")
            
            # Count total rows
            print("📊 Counting rows...")
            total_rows = sum(1 for _ in open(filepath)) - 1
            print(f"   ✅ Total rows: {total_rows:,}")
            
            # Create dataset record
            print("💾 Creating dataset record...")
            dataset = DatasetUpload(
                user_id=user_id,
                file_name=file.filename,
                file_path=filepath,
                upload_type='training',
                total_rows=total_rows,
                status='processing'
            )
            db.session.add(dataset)
            db.session.flush()
            db.session.commit()
            print(f"   ✅ Dataset ID: {dataset.id}")
            
            # ════════════════════════════════════════════════
            # SEQUENTIAL PROCESSING - No threading
            # ════════════════════════════════════════════════
            chunk_size = 100000  # Larger chunks for fewer DB commits
            total_chunks = (total_rows + chunk_size - 1) // chunk_size
            
            print(f"\n🔄 Processing {total_rows:,} rows in {total_chunks} chunks...")
            print(f"   Chunk size: {chunk_size:,} rows")
            print("-"*70)
            
            start_time = datetime.now()
            processed_rows = 0
            
            # Process each chunk sequentially
            for chunk_num, chunk in enumerate(pd.read_csv(filepath, chunksize=chunk_size), 1):
                chunk_start = datetime.now()
                print(f"   📦 Processing chunk {chunk_num}/{total_chunks} ({len(chunk):,} rows)...")
                
                # Convert chunk to dicts
                df = chunk.copy()
                
                # Clean data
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
                
                # Handle fraud column
                if 'is_fraud' in df.columns:
                    df['is_fraud'] = df['is_fraud'].fillna(0).astype(bool)
                else:
                    df['is_fraud'] = False
                
                # Replace NaN with None
                df = df.where(pd.notna(df), None)
                
                # Add constant columns
                df['dataset_id'] = dataset.id
                df['is_for_training'] = True
                df['is_fraud_actual'] = df['is_fraud'] if 'is_fraud' in df.columns else False
                
                # Remove original is_fraud
                if 'is_fraud' in df.columns:
                    df = df.drop(columns=['is_fraud'])
                
                # Convert to dicts for bulk insert
                mappings = df.to_dict('records')
                
                # Bulk insert
                db.session.bulk_insert_mappings(Transaction, mappings)
                db.session.commit()
                
                processed_rows += len(mappings)
                
                chunk_time = (datetime.now() - chunk_start).total_seconds()
                speed = len(mappings) / chunk_time if chunk_time > 0 else 0
                print(f"      ✅ {processed_rows:,}/{total_rows:,} rows ({speed:.0f} rows/sec)")
            
            # Update dataset
            dataset.status = 'completed'
            dataset.processed_at = datetime.utcnow()
            db.session.commit()
            
            total_time = (datetime.now() - start_time).total_seconds()
            
            print("\n" + "="*70)
            print(f"✅ UPLOAD COMPLETE!")
            print(f"   📊 Total rows inserted: {processed_rows:,}")
            print(f"   ⏱️  Time taken: {total_time:.1f}s")
            print(f"   🚀 Speed: {processed_rows/total_time:,.0f} rows/second")
            print("="*70)
            
            return {
                'success': True,
                'message': f'Training data uploaded! {processed_rows:,} transactions added.',
                'dataset_id': dataset.id,
                'row_count': processed_rows,
                'time_taken': total_time,
                'speed': f"{processed_rows/total_time:,.0f} rows/sec"
            }
            
        except Exception as e:
            db.session.rollback()
            print(f"\n❌ FATAL ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'message': f'Error uploading training data: {str(e)}'
            }
    
    @staticmethod
    def upload_prediction_data(file, user_id: int, model, model_entry, metadata) -> Dict[str, Any]:
        """
        Sequential prediction upload - Optimized for SQLite.
        """
        print("\n" + "="*70)
        print("🚀 STARTING PREDICTION")
        print("="*70)
        
        try:
            # Validate
            if not file or file.filename == '':
                return {'success': False, 'message': 'No file provided'}
            
            if not file.filename.lower().endswith('.csv'):
                return {'success': False, 'message': 'Please upload a CSV file'}
            
            # Save file
            print("📁 Saving uploaded file...")
            filepath = save_uploaded_file(file, 'uploads/predictions')
            file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"   ✅ File saved: {filepath}")
            print(f"   📊 File size: {file_size_mb:.1f} MB")
            
            # Count total rows
            print("📊 Counting rows...")
            total_rows = sum(1 for _ in open(filepath)) - 1
            print(f"   ✅ Total rows: {total_rows:,}")
            
            # Create dataset record
            print("💾 Creating dataset record...")
            dataset = DatasetUpload(
                user_id=user_id,
                file_name=file.filename,
                file_path=filepath,
                upload_type='prediction',
                total_rows=total_rows,
                status='processing'
            )
            db.session.add(dataset)
            db.session.flush()
            db.session.commit()
            print(f"   ✅ Dataset ID: {dataset.id}")
            
            threshold = model_entry.threshold
            chunk_size = 100000
            total_chunks = (total_rows + chunk_size - 1) // chunk_size
            
            print(f"\n🔄 Processing {total_rows:,} rows in {total_chunks} chunks...")
            print(f"   Chunk size: {chunk_size:,} rows")
            print("-"*70)
            
            start_time = datetime.now()
            processed_rows = 0
            fraud_count = 0
            
            # Process each chunk sequentially
            for chunk_num, chunk in enumerate(pd.read_csv(filepath, chunksize=chunk_size), 1):
                chunk_start = datetime.now()
                print(f"   📦 Processing chunk {chunk_num}/{total_chunks} ({len(chunk):,} rows)...")
                
                # Predict
                proba = model.predict_proba(chunk)[:, 1]
                predictions = (proba >= threshold).astype(int)
                chunk_fraud = int(predictions.sum())
                fraud_count += chunk_fraud
                
                # Convert chunk to dicts
                df = chunk.copy()
                
                # Clean data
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
                df['dataset_id'] = dataset.id
                df['is_for_training'] = False
                df['fraud_probability'] = proba
                df['is_fraud_predicted'] = predictions
                
                # Convert to dicts for bulk insert
                mappings = df.to_dict('records')
                
                # Bulk insert
                db.session.bulk_insert_mappings(Transaction, mappings)
                db.session.commit()
                
                processed_rows += len(mappings)
                
                chunk_time = (datetime.now() - chunk_start).total_seconds()
                speed = len(mappings) / chunk_time if chunk_time > 0 else 0
                print(f"      ✅ {processed_rows:,}/{total_rows:,} rows ({speed:.0f} rows/sec) - {chunk_fraud:,} fraud")
            
            # Update dataset
            dataset.status = 'completed'
            dataset.fraud_count = fraud_count
            dataset.processed_at = datetime.utcnow()
            db.session.commit()
            
            total_time = (datetime.now() - start_time).total_seconds()
            
            print("\n" + "="*70)
            print(f"✅ PREDICTION COMPLETE!")
            print(f"   📊 Total rows processed: {processed_rows:,}")
            print(f"   🚨 Total fraud cases: {fraud_count:,}")
            print(f"   ⏱️  Time taken: {total_time:.1f}s")
            print(f"   🚀 Speed: {processed_rows/total_time:,.0f} rows/second")
            print("="*70)
            
            return {
                'success': True,
                'message': f'Predictions complete! Found {fraud_count:,} fraud cases.',
                'dataset_id': dataset.id,
                'row_count': processed_rows,
                'fraud_count': fraud_count,
                'time_taken': total_time,
                'speed': f"{processed_rows/total_time:,.0f} rows/sec"
            }
            
        except Exception as e:
            db.session.rollback()
            print(f"\n❌ FATAL ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'message': f'Error during prediction: {str(e)}'
            }

    @staticmethod
    def get_training_datasets() -> list:
        """Get all training datasets"""
        return DatasetUpload.query.filter_by(upload_type='training').order_by(
            DatasetUpload.uploaded_at.desc()
        ).all()
    
    @staticmethod
    def get_prediction_datasets(user_id: Optional[int] = None) -> list:
        """Get all prediction datasets, optionally filtered by user"""
        query = DatasetUpload.query.filter_by(upload_type='prediction')
        if user_id:
            query = query.filter_by(user_id=user_id)
        return query.order_by(DatasetUpload.uploaded_at.desc()).all()
    
    @staticmethod
    def get_dataset(dataset_id: int) -> Optional[DatasetUpload]:
        """Get a specific dataset by ID"""
        return DatasetUpload.query.get_or_404(dataset_id)
    
    @staticmethod
    def get_dataset_transactions(dataset_id: int) -> list:
        """Get all transactions for a dataset"""
        return Transaction.query.filter_by(dataset_id=dataset_id).all()
    
    @staticmethod
    def delete_dataset(dataset_id: int) -> Dict[str, Any]:
        """Delete a dataset and its transactions"""
        try:
            dataset = DatasetUpload.query.get_or_404(dataset_id)
            
            # Delete file from filesystem
            try:
                if os.path.exists(dataset.file_path):
                    os.remove(dataset.file_path)
            except:
                pass
            
            db.session.delete(dataset)
            db.session.commit()
            
            return {
                'success': True,
                'message': f'Dataset {dataset.file_name} deleted successfully'
            }
            
        except Exception as e:
            db.session.rollback()
            return {
                'success': False,
                'message': f'Error deleting dataset: {str(e)}'
            }
    
    @staticmethod
    def get_dataset_stats() -> Dict[str, Any]:
        """Get statistics about datasets"""
        total_training = DatasetUpload.query.filter_by(upload_type='training').count()
        total_prediction = DatasetUpload.query.filter_by(upload_type='prediction').count()
        total_transactions = Transaction.query.count()
        
        return {
            'total_training_datasets': total_training,
            'total_prediction_datasets': total_prediction,
            'total_transactions': total_transactions
        }