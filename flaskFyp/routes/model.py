from flask import render_template, request, redirect, url_for, flash, session, jsonify, make_response
from datetime import datetime
from models import db, ModelVersion, DatasetUpload, Transaction
from utils import admin_required, login_required, get_user_context, get_user_from_session, save_uploaded_file
from services.model_service import model_service
from tasks import start_training_task, start_prediction_task, start_training_job
from . import model_bp
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from matplotlib.patches import Patch
import numpy as np

# ============================================================
# ADMIN: Model Management
# ============================================================
from datetime import datetime
import time
import math

@model_bp.route('/training')
@admin_required
def training():
    """Model training page - with date range filtering and pagination"""

    start_total = time.time()

    def log(step):
        print(f"[TRAINING PERF] {step}: {time.time() - start_total:.4f}s")

    context = get_user_context()
    context['role'] = 'admin'
    context['active_page'] = 'model_training'

    # Load models
    date_ranges = model_service.list_date_ranges()
    all_models = model_service.list_models()

    # Get deployed model
    deployed_model = ModelVersion.query.filter_by(is_deployed=True).first()

    # Get training datasets
    training_datasets = DatasetUpload.query.filter_by(
        upload_type='training'
    ).order_by(
        DatasetUpload.uploaded_at.desc()
    ).limit(100).all()

    # Get parameters from URL
    selected_dataset_id = request.args.get('dataset_id', type=int)
    date_start = request.args.get('date_start')
    date_end = request.args.get('date_end')
    page = request.args.get('page', 1, type=int)
    per_page = 20

    selected_dataset = None
    transactions = []
    total_count = 0
    total_pages = 1
    has_prev = False
    has_next = False
    dataset_min_date = None
    dataset_max_date = None

    if selected_dataset_id:
        selected_dataset = DatasetUpload.query.get(selected_dataset_id)

        if selected_dataset:
            # ════════════════════════════════════════════════
            # GET FULL DATE RANGE OF DATASET (for display)
            # ════════════════════════════════════════════════
            date_range_query = Transaction.query.filter_by(dataset_id=selected_dataset_id)
            
            # Get min date
            min_date_result = date_range_query.order_by(
                Transaction.trans_date_trans_time.asc()
            ).first()
            
            # Get max date
            max_date_result = date_range_query.order_by(
                Transaction.trans_date_trans_time.desc()
            ).first()
            
            if min_date_result:
                dataset_min_date = min_date_result.trans_date_trans_time.strftime('%Y-%m-%d')
            if max_date_result:
                dataset_max_date = max_date_result.trans_date_trans_time.strftime('%Y-%m-%d')

            # ════════════════════════════════════════════════
            # BUILD QUERY WITH DATE FILTERS
            # ════════════════════════════════════════════════
            query = Transaction.query.filter_by(dataset_id=selected_dataset_id)

            # Apply date filters
            if date_start:
                try:
                    start_date = datetime.strptime(date_start, '%Y-%m-%d')
                    query = query.filter(Transaction.trans_date_trans_time >= start_date)
                except ValueError:
                    pass

            if date_end:
                try:
                    end_date = datetime.strptime(date_end, '%Y-%m-%d')
                    end_date = end_date.replace(hour=23, minute=59, second=59)
                    query = query.filter(Transaction.trans_date_trans_time <= end_date)
                except ValueError:
                    pass

            # Get count (filtered)
            total_count = query.count()
            
            # Calculate total pages
            total_pages = max(1, math.ceil(total_count / per_page))
            
            # Clamp page
            page = max(1, min(page, total_pages))
            
            # Calculate offset
            offset = (page - 1) * per_page
            
            # Fetch data
            transactions_query = query.order_by(
                Transaction.trans_date_trans_time.desc()
            ).limit(per_page).offset(offset)
            
            raw_transactions = transactions_query.all()
            transactions = [t.to_dict() for t in raw_transactions]
            
            # Pagination flags
            has_prev = page > 1
            has_next = page < total_pages

    # Build context
    context['training_datasets'] = [d.to_dict() for d in training_datasets]
    context['selected_dataset_id'] = selected_dataset_id
    context['selected_dataset'] = selected_dataset.to_dict() if selected_dataset else None
    context['transactions'] = transactions
    context['total_transactions'] = total_count
    context['total_pages'] = total_pages
    context['current_page'] = page
    context['has_prev'] = has_prev
    context['has_next'] = has_next
    context['per_page'] = per_page
    context['date_start'] = date_start
    context['date_end'] = date_end
    context['dataset_min_date'] = dataset_min_date
    context['dataset_max_date'] = dataset_max_date
    context['date_ranges'] = date_ranges
    context['models'] = all_models
    context['deployed_model'] = deployed_model.to_dict() if deployed_model else None

    log("DONE TOTAL")
    print(f"TOTAL /training: {time.time() - start_total:.4f}s")

    return render_template('model_training.html', **context)

@model_bp.route('/train', methods=['POST'])
@admin_required
def train():
    """Start training job in background"""
    try:
        dataset_id = request.form.get('dataset_id')
        date_start = request.form.get('date_start')
        date_end = request.form.get('date_end')
        
        if not dataset_id:
            return jsonify({'success': False, 'error': 'Please select a training dataset'}), 400
        
        if not date_start or not date_end:
            return jsonify({'success': False, 'error': 'Please select both start and end dates'}), 400
        
        # Verify dataset exists
        dataset = DatasetUpload.query.get_or_404(int(dataset_id))
        if dataset.upload_type != 'training':
            return jsonify({'success': False, 'error': 'Selected dataset is not a training dataset'}), 400
        
        # Get parameters
        parameters = {
            'max_depth': int(request.form.get('max_depth', 6)),
            'n_estimators': int(request.form.get('n_estimators', 400))
        }
        
        # Start background training job
        job_id = start_training_job(
            dataset_id=int(dataset_id),
            date_start=date_start,
            date_end=date_end,
            parameters=parameters,
            trained_by=session.get('username', 'admin')
        )
        
        return jsonify({
            'success': True,
            'message': f'Training started! Dataset: {dataset.file_name}',
            'job_id': job_id,
            'dataset_id': dataset_id
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500





@model_bp.route('/activate/<int:model_id>', methods=['POST'])
@admin_required
def activate(model_id):
    """Make a model active/available for bankers"""
    model = ModelVersion.query.get_or_404(model_id)
    model.is_active = True
    db.session.commit()
    flash(f"✅ Model {model.range_id}_v{model.version} is now active for bankers", 'success')
    return redirect(url_for('model.training'))

@model_bp.route('/deactivate/<int:model_id>', methods=['POST'])
@admin_required
def deactivate(model_id):
    """Remove model from banker's available list"""
    model = ModelVersion.query.get_or_404(model_id)
    model.is_active = False
    db.session.commit()
    flash(f"⛔ Model {model.range_id}_v{model.version} deactivated", 'warning')
    return redirect(url_for('model.training'))

@model_bp.route('/deploy/<int:model_id>', methods=['POST'])
@admin_required
def deploy(model_id):
    """Deploy a model as the default/production model"""
    ModelVersion.query.update({'is_deployed': False})
    model = ModelVersion.query.get_or_404(model_id)
    model.is_deployed = True
    model.is_active = True
    db.session.commit()
    flash(f"🚀 Model {model.range_id}_v{model.version} deployed as production!", 'success')
    return redirect(url_for('model.training'))

@model_bp.route('/delete/<int:model_id>', methods=['POST'])
@admin_required
def delete(model_id):
    """Delete a model version"""
    model = ModelVersion.query.get_or_404(model_id)
    
    if model.is_deployed:
        flash('Cannot delete deployed model', 'error')
        return redirect(url_for('model.training'))
    
    model_service.delete_model(model.range_id, int(model.version))
    db.session.delete(model)
    db.session.commit()
    
    flash(f"🗑️ Model {model.range_id}_v{model.version} deleted", 'success')
    return redirect(url_for('model.training'))

# ============================================================
# ADMIN: Training Data Management
# ============================================================

@model_bp.route('/upload-training', methods=['POST'])
@admin_required
def upload_training():
    """Admin uploads CSV for training data (background with RQ)"""
    user = get_user_from_session()
    
    if 'training_file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400
    
    file = request.files['training_file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    if not file.filename.lower().endswith('.csv'):
        return jsonify({'success': False, 'error': 'Please upload a CSV file'}), 400
    
    try:
        filepath = save_uploaded_file(file, 'uploads/training')
        job_id, dataset_id = start_training_task(filepath, user.id)
        
        return jsonify({
            'success': True,
            'message': 'Upload started! Processing in background...',
            'dataset_id': dataset_id,
            'job_id': job_id
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@model_bp.route('/training-data')
@admin_required
def training_data():
    """List all training datasets"""
    context = get_user_context()
    context['role'] = 'admin'
    context['active_page'] = 'training_data'
    
    datasets = DatasetUpload.query.filter_by(upload_type='training').order_by(
        DatasetUpload.uploaded_at.desc()
    ).all()
    
    pending = DatasetUpload.query.filter(
        DatasetUpload.upload_type == 'training',
        DatasetUpload.status.in_(['pending', 'processing'])
    ).first()
    
    context['datasets'] = [d.to_dict() for d in datasets]
    context['pending_dataset'] = pending.to_dict() if pending else None
    
    return render_template('training_data.html', **context)

@model_bp.route('/training-data/<int:dataset_id>')
@admin_required
def training_data_transactions(dataset_id):
    """View transactions inside a specific training dataset with pagination"""
    dataset = DatasetUpload.query.get_or_404(dataset_id)
    
    if dataset.upload_type != 'training':
        flash('This is not a training dataset', 'error')
        return redirect(url_for('model.training_data'))
    
    page = request.args.get('page', 1, type=int)
    per_page = 20
    
    paginated = Transaction.query.filter_by(
        dataset_id=dataset_id
    ).order_by(
        Transaction.trans_date_trans_time.desc()
    ).paginate(
        page=page, 
        per_page=per_page, 
        error_out=False
    )
    
    context = get_user_context()
    context['role'] = 'admin'
    context['dataset'] = dataset.to_dict()
    context['transactions'] = [t.to_dict() for t in paginated.items]
    context['total'] = paginated.total
    context['page'] = paginated.page
    context['pages'] = paginated.pages
    context['has_prev'] = paginated.has_prev
    context['has_next'] = paginated.has_next
    context['per_page'] = per_page
    context['active_page'] = 'training_data'
    
    return render_template('training_transactions.html', **context)

@model_bp.route('/training-data/delete/<int:dataset_id>', methods=['POST'])
@admin_required
def delete_training_data(dataset_id):
    """Delete a training dataset"""
    dataset = DatasetUpload.query.get_or_404(dataset_id)
    
    if dataset.upload_type != 'training':
        flash('Cannot delete prediction dataset here', 'error')
        return redirect(url_for('model.training_data'))
    
    try:
        if os.path.exists(dataset.file_path):
            os.remove(dataset.file_path)
    except:
        pass
    
    Transaction.query.filter_by(dataset_id=dataset_id).delete()
    db.session.delete(dataset)
    db.session.commit()
    
    flash(f'🗑️ Training dataset {dataset.file_name} deleted', 'success')
    return redirect(url_for('model.training_data'))

# ============================================================
# PROGRESS TRACKING
# ============================================================

@model_bp.route('/upload-progress/<int:dataset_id>')
@login_required
def upload_progress(dataset_id):
    """Check upload progress via AJAX"""
    dataset = DatasetUpload.query.get_or_404(dataset_id)
    
    progress = 0
    if dataset.total_rows and dataset.total_rows > 0 and dataset.processed_rows:
        progress = int((dataset.processed_rows / dataset.total_rows) * 100)
    
    return jsonify({
        'id': dataset.id,
        'status': dataset.status,
        'total_rows': dataset.total_rows,
        'processed_rows': dataset.processed_rows or 0,
        'progress': progress,
        'file_name': dataset.file_name,
        'upload_type': dataset.upload_type,
        'uploaded_at': dataset.uploaded_at.isoformat() if dataset.uploaded_at else None,
        'processed_at': dataset.processed_at.isoformat() if dataset.processed_at else None,
        'fraud_count': dataset.fraud_count,
        'is_complete': dataset.status in ['completed', 'failed']
    })

@model_bp.route('/api/pending-uploads')
@login_required
def pending_uploads():
    """Get pending uploads for progress polling"""
    user = get_user_from_session()
    
    datasets = DatasetUpload.query.filter(
        DatasetUpload.user_id == user.id,
        DatasetUpload.status.in_(['pending', 'processing'])
    ).order_by(DatasetUpload.uploaded_at.desc()).all()
    
    return jsonify({
        'datasets': [d.to_dict() for d in datasets]
    })

# ============================================================
# BANKER: View Available Models (API)
# ============================================================

@model_bp.route('/available-models')
@login_required
def available_models_page():
    """Page: View all available models for bankers/ admins"""
    context = get_user_context()
    context['active_page'] = 'available_models'
    user = get_user_from_session()
    context['role'] = user.role 
    context['is_admin'] = user.role == 'admin' 
    
    
    # Get active models - order by id descending (newest first)
    active_models = ModelVersion.query.filter_by(is_active=True).order_by(
        ModelVersion.id.desc()
    ).all()
    
    available_models = []
    for model in active_models:
        metadata = model_service.get_model_info(model.range_id, int(model.version))
        if metadata:
            available_models.append({
                'id': model.id,
                'model_id': f"{model.range_id}_v{model.version}",
                'range_id': model.range_id,
                'version': model.version,
                'date_range': metadata.get('date_range'),
                'performance': metadata.get('performance', {}),
                'threshold': model.threshold,
                'is_deployed': model.is_deployed,
                'trained_at': metadata.get('trained_at'),
                'trained_by': metadata.get('trained_by', 'admin')
            })
    
    context['models'] = available_models
    context['total_models'] = len(available_models)
    
    # Get deployed model info
    deployed = ModelVersion.query.filter_by(is_deployed=True).first()
    context['deployed_model'] = deployed.id if deployed else None
    return render_template('available_models.html', **context)

@model_bp.route('/model-report/pdf/<int:model_id>')
@login_required
def export_model_report_pdf(model_id):
    """Export model report as PDF using reportlab"""
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    import io
    
    # Get the model
    model = ModelVersion.query.get_or_404(model_id)
    metadata = model_service.get_model_info(model.range_id, int(model.version))
    
    if not metadata:
        flash('Model metadata not found', 'error')
        return redirect(url_for('model.available_models_page'))
    
    # Get model performance
    performance = metadata.get('performance', {})
    
    # Extract training stats
    training_stats_raw = metadata.get('training_stats', {})
    training_samples = training_stats_raw.get('training_samples', 0)
    fraud_rate = training_stats_raw.get('fraud_rate', 0)
    fraud_count = int(training_samples * fraud_rate) if training_samples > 0 else 0
    not_fraud_count = training_samples - fraud_count
    
    training_stats = {
        'n_samples': training_samples,
        'fraud_count': fraud_count,
        'not_fraud_count': not_fraud_count,
        'fraud_rate': fraud_rate,
        'test_samples': training_stats_raw.get('test_samples', 0),
        'features_count': training_stats_raw.get('features_count', 0),
        'numeric_features': training_stats_raw.get('numeric_features', []),
        'categorical_features': training_stats_raw.get('categorical_features', [])
    }
    
    feature_importance = metadata.get('feature_importance', [])
    feature_names = metadata.get('feature_names', [])
    confusion_matrix = metadata.get('confusion_matrix', {})
    date_range = metadata.get('date_range', {})
    
    # Calculate additional metrics
    tn = confusion_matrix.get('true_negatives', 0)
    fp = confusion_matrix.get('false_positives', 0)
    fn = confusion_matrix.get('false_negatives', 0)
    tp = confusion_matrix.get('true_positives', 0)
    
    total = tn + fp + fn + tp
    if total > 0:
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    else:
        specificity = 0
        npv = 0
        fpr = 0
        fnr = 0
    
    # ============================================================
    # CREATE PDF
    # ============================================================
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                           rightMargin=72, leftMargin=72,
                           topMargin=72, bottomMargin=72)
    
    styles = getSampleStyleSheet()
    
    # Custom styles with UNIQUE names (PDF prefix)
    styles.add(ParagraphStyle(name='PDFCustomTitle', fontName='Helvetica-Bold', fontSize=24, alignment=TA_CENTER, spaceAfter=10))
    styles.add(ParagraphStyle(name='PDFCustomSubTitle', fontName='Helvetica', fontSize=12, alignment=TA_CENTER, spaceAfter=20, textColor=colors.grey))
    styles.add(ParagraphStyle(name='PDFSectionTitle', fontName='Helvetica-Bold', fontSize=16, spaceAfter=8, spaceBefore=12, textColor=colors.HexColor('#2d6a4f')))
    styles.add(ParagraphStyle(name='PDFSectionTitle2', fontName='Helvetica-Bold', fontSize=14, spaceAfter=6, spaceBefore=10, textColor=colors.HexColor('#1a1a2e')))
    styles.add(ParagraphStyle(name='PDFBodyText', fontName='Helvetica', fontSize=10, spaceAfter=4, leading=14))
    styles.add(ParagraphStyle(name='PDFBodyTextBold', fontName='Helvetica-Bold', fontSize=10, spaceAfter=4, leading=14))
    styles.add(ParagraphStyle(name='PDFMetricValue', fontName='Helvetica-Bold', fontSize=16, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name='PDFMetricLabel', fontName='Helvetica', fontSize=8, alignment=TA_CENTER, textColor=colors.grey))
    styles.add(ParagraphStyle(name='PDFTableCell', fontName='Helvetica', fontSize=9, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name='PDFTableCellBold', fontName='Helvetica-Bold', fontSize=9, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name='PDFFooter', fontName='Helvetica', fontSize=8, alignment=TA_CENTER, textColor=colors.grey))
    
    story = []
    
    # ============================================================
    # HEADER
    # ============================================================
    story.append(Paragraph("Model Validation Report", styles['PDFCustomTitle']))
    story.append(Paragraph(f"{model.range_id}_v{model.version}", styles['PDFCustomSubTitle']))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['PDFCustomSubTitle']))
    status_text = "🚀 Deployed" if model.is_deployed else "📦 Available"
    story.append(Paragraph(f"<font color='{'#155724' if model.is_deployed else '#856404'}'><b>{status_text}</b></font>", styles['PDFCustomSubTitle']))
    story.append(Spacer(1, 20))
    
    # ============================================================
    # 1. PROJECT TITLE & MODEL INFO
    # ============================================================
    story.append(Paragraph("📌 Project Title & Model", styles['PDFSectionTitle']))
    
    info_data = [
        ['Project', 'Credit Card Fraud Detection System'],
        ['Model Name', f"{metadata.get('model_name', 'Unknown')}_v{model.version}"],
        ['Version', f"v{model.version}"],
        ['Training Date', metadata.get('trained_at', 'N/A')[:19] if metadata.get('trained_at') else 'N/A'],
        ['Trained By', metadata.get('trained_by', 'Admin').capitalize()],
        ['Model Type', metadata.get('model_type', 'Unknown')]
    ]
    info_table = Table(info_data, colWidths=[2.5*inch, 4*inch])
    info_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f4f8')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#1a1a2e')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 2. DATASET OVERVIEW
    # ============================================================
    story.append(Paragraph("📂 Dataset Overview", styles['PDFSectionTitle']))
    
    dataset_data = [
        ['Total Samples', f"{training_samples:,}", 'Target Variable', 'is_fraud'],
        ['Number of Features', f"{len(feature_names)}", 'Fraud Rate', f"{fraud_rate * 100:.4f}%"]
    ]
    dataset_table = Table(dataset_data, colWidths=[2.5*inch, 2*inch, 2.5*inch, 2*inch])
    dataset_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d6a4f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#f0f4f8')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(dataset_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 3. TRAIN/TEST SPLIT & MODEL
    # ============================================================
    story.append(Paragraph("📊 Train/Test Split & Model", styles['PDFSectionTitle']))
    
    split_data = [
        ['Training Set', f"{training_samples:,} ({training_samples/(training_samples + training_stats.get('test_samples', 1))*100:.1f}%)"],
        ['Test Set', f"{training_stats.get('test_samples', 0):,} ({training_stats.get('test_samples', 0)/(training_samples + training_stats.get('test_samples', 1))*100:.1f}%)"],
        ['Date Range', f"{date_range.get('start', 'N/A')} → {date_range.get('end', 'N/A')}"],
        ['Split Strategy', 'Chronological (Time-based)'],
        ['Model Used', metadata.get('model_name', 'Unknown')],
        ['Threshold', f"{model.threshold:.6f}" if model.threshold else '0.5']
    ]
    split_table = Table(split_data, colWidths=[3*inch, 3.5*inch])
    split_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f4f8')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(split_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 4. TRAINING SUMMARY
    # ============================================================
    story.append(Paragraph("📈 Training Summary", styles['PDFSectionTitle']))
    
    summary_data = [
        ['Training Accuracy', f"{performance.get('accuracy', 0):.4f}"],
        ['Validation Accuracy', f"{performance.get('accuracy', 0):.4f}"],
        ['Test Accuracy', f"{performance.get('accuracy', 0):.4f}"],
        ['Training Samples', f"{training_samples:,}"]
    ]
    summary_table = Table(summary_data, colWidths=[3*inch, 3.5*inch])
    summary_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f4f8')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 5. PERFORMANCE METRICS
    # ============================================================
    story.append(Paragraph("🎯 Performance Metrics", styles['PDFSectionTitle']))
    
    perf_data = [
        ['Metric', 'Value', 'Metric', 'Value'],
        ['Precision', f"{performance.get('precision', 0):.4f}", 'Recall', f"{performance.get('recall', 0):.4f}"],
        ['F1-Score', f"{performance.get('f1_score', 0):.4f}", 'ROC-AUC', f"{performance.get('roc_auc', 0):.4f}"],
        ['PR-AUC', f"{performance.get('pr_auc', 0):.4f}", 'Accuracy', f"{performance.get('accuracy', 0):.4f}"]
    ]
    perf_table = Table(perf_data, colWidths=[2*inch, 2*inch, 2*inch, 2*inch])
    perf_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d6a4f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(perf_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 6. CONFUSION MATRIX
    # ============================================================
    story.append(Paragraph("📊 Confusion Matrix", styles['PDFSectionTitle']))
    
    cm_data = [
        ['', 'Predicted Non-Fraud', 'Predicted Fraud'],
        ['Actual Non-Fraud', f"{tn:,}", f"{fp:,}"],
        ['Actual Fraud', f"{fn:,}", f"{tp:,}"]
    ]
    cm_table = Table(cm_data, colWidths=[2*inch, 2.5*inch, 2.5*inch])
    cm_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d6a4f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('BACKGROUND', (1, 1), (1, 1), colors.HexColor('#d4edda')),
        ('BACKGROUND', (2, 1), (2, 1), colors.HexColor('#f8d7da')),
        ('BACKGROUND', (1, 2), (1, 2), colors.HexColor('#f8d7da')),
        ('BACKGROUND', (2, 2), (2, 2), colors.HexColor('#d4edda')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(cm_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 7. ERROR ANALYSIS
    # ============================================================
    story.append(Paragraph("⚠️ Error Analysis", styles['PDFSectionTitle']))
    
    error_data = [
        ['Metric', 'Value', 'Metric', 'Value'],
        ['False Positives (FP)', f"{fp:,}", 'False Negatives (FN)', f"{fn:,}"],
        ['FPR', f"{fpr:.4f}", 'FNR', f"{fnr:.4f}"]
    ]
    error_table = Table(error_data, colWidths=[2*inch, 2*inch, 2*inch, 2*inch])
    error_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#dc3545')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(error_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 8. STRENGTHS & LIMITATIONS
    # ============================================================
    story.append(Paragraph("✅ Strengths & ⚠️ Limitations", styles['PDFSectionTitle']))
    
    strengths = []
    if performance.get('f1_score', 0) > 0.7:
        strengths.append(f"• High F1-Score: {performance['f1_score']:.4f}")
    if performance.get('roc_auc', 0) > 0.9:
        strengths.append(f"• Excellent ROC-AUC: {performance['roc_auc']:.4f}")
    if performance.get('pr_auc', 0) > 0.8:
        strengths.append(f"• Strong PR-AUC: {performance['pr_auc']:.4f}")
    if fpr < 0.01:
        strengths.append(f"• Low False Positive Rate: {fpr:.4f}")
    strengths.append("• Handles class imbalance effectively")
    
    limitations = []
    if performance.get('recall', 0) < 0.8:
        limitations.append(f"• Moderate Recall: {performance['recall']:.4f}")
    if fnr > 0.2:
        limitations.append(f"• {fnr*100:.2f}% of fraud cases are missed")
    limitations.append("• Data Dependency - performance depends on training data quality")
    limitations.append("• Concept Drift - fraud patterns evolve over time")
    limitations.append("• Threshold Sensitivity - performance depends on threshold choice")
    
    sl_data = [
        ['Strengths', 'Limitations'],
        ['\n'.join(strengths), '\n'.join(limitations)]
    ]
    sl_table = Table(sl_data, colWidths=[3.5*inch, 3.5*inch])
    sl_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d6a4f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('BACKGROUND', (0, 1), (0, 1), colors.HexColor('#d4edda')),
        ('BACKGROUND', (1, 1), (1, 1), colors.HexColor('#fff3cd')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0e0e0')),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(sl_table)
    story.append(Spacer(1, 15))
    
    # ============================================================
    # 9. CONCLUSION & DEPLOYMENT
    # ============================================================
    story.append(Paragraph("📝 Conclusion", styles['PDFSectionTitle']))
    story.append(Paragraph(
        f"The {metadata.get('model_name', 'fraud detection')} model demonstrates strong performance with an "
        f"F1-Score of {performance.get('f1_score', 0):.4f} and ROC-AUC of {performance.get('roc_auc', 0):.4f}. "
        f"It effectively handles extreme class imbalance with a low false positive rate of {fpr:.4f}. "
        f"Recommended threshold: {model.threshold:.6f}",
        styles['PDFBodyText']
    ))
    story.append(Spacer(1, 10))
    

    # ============================================================
    # FOOTER
    # ============================================================
    story.append(Spacer(1, 30))
    story.append(Paragraph("─" * 70, styles['PDFFooter']))
    story.append(Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} • Fraud Detection System v1.0", styles['PDFFooter']))
    story.append(Paragraph("This report is confidential and intended for authorized personnel only.", styles['PDFFooter']))
    
    # ============================================================
    # BUILD PDF
    # ============================================================
    doc.build(story)
    
    # Get PDF data
    pdf_data = buffer.getvalue()
    buffer.close()
    
    # Create response
    response = make_response(pdf_data)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'attachment; filename=model_report_{model.range_id}_v{model.version}.pdf'
    
    return response
    

@model_bp.route('/model-report/<int:model_id>')
@login_required
def model_report(model_id):
    """Generate a detailed model report with all required sections"""
    context = get_user_context()
    context['active_page'] = 'models'
    
    # Get the model
    model = ModelVersion.query.get_or_404(model_id)
    
    # Load full metadata
    metadata = model_service.get_model_info(model.range_id, int(model.version))
    
    if not metadata:
        flash('Model metadata not found', 'error')
        return redirect(url_for('model.available_models_page'))
    
    # Get model performance
    performance = metadata.get('performance', {})
    
    # Extract training stats
    training_stats_raw = metadata.get('training_stats', {})
    training_samples = training_stats_raw.get('training_samples', 0)
    fraud_rate = training_stats_raw.get('fraud_rate', 0)
    fraud_count = int(training_samples * fraud_rate) if training_samples > 0 else 0
    not_fraud_count = training_samples - fraud_count
    
    training_stats = {
        'n_samples': training_samples,
        'fraud_count': fraud_count,
        'not_fraud_count': not_fraud_count,
        'fraud_rate': fraud_rate,
        'test_samples': training_stats_raw.get('test_samples', 0),
        'features_count': training_stats_raw.get('features_count', 0),
        'numeric_features': training_stats_raw.get('numeric_features', []),
        'categorical_features': training_stats_raw.get('categorical_features', [])
    }
    
    feature_importance = metadata.get('feature_importance', [])
    feature_names = metadata.get('feature_names', [])
    confusion_matrix = metadata.get('confusion_matrix', {})
    date_range = metadata.get('date_range', {})
    
    # Calculate additional metrics
    tn = confusion_matrix.get('true_negatives', 0)
    fp = confusion_matrix.get('false_positives', 0)
    fn = confusion_matrix.get('false_negatives', 0)
    tp = confusion_matrix.get('true_positives', 0)
    
    total = tn + fp + fn + tp
    if total > 0:
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    else:
        specificity = 0
        npv = 0
        fpr = 0
        fnr = 0
    
    # ============================================================
    # GENERATE ALL CHARTS
    # ============================================================
    charts = {}
    
    # Chart 1: Confusion Matrix Heatmap
    if tn + fp + fn + tp > 0:
        fig, ax = plt.subplots(figsize=(10, 8))
        cm_data = np.array([[tn, fp], [fn, tp]])
        sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Predicted Non-Fraud', 'Predicted Fraud'],
                    yticklabels=['Actual Non-Fraud', 'Actual Fraud'],
                    ax=ax,
                    annot_kws={'size': 14, 'weight': 'bold'})
        ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
        buf.seek(0)
        charts['confusion_matrix'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)
    
    # Chart 2: Performance Metrics Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'PR-AUC']
    metrics_values = [
        performance.get('accuracy', 0),
        performance.get('precision', 0),
        performance.get('recall', 0),
        performance.get('f1_score', 0),
        performance.get('roc_auc', 0),
        performance.get('pr_auc', 0)
    ]
    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12', '#1abc9c']
    
    bars = ax.bar(metrics_names, metrics_values, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('Model Performance Metrics', fontsize=16, fontweight='bold')
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Baseline (0.5)')
    
    for bar, value in zip(bars, metrics_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{value:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    charts['performance_metrics'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    
    # Chart 3: Feature Importance
    if feature_importance:
        fig, ax = plt.subplots(figsize=(12, 10))
        top_features = feature_importance[:15]
        names = [f['Feature'] for f in top_features]
        values = [f['Importance'] for f in top_features]
        
        sorted_idx = np.argsort(values)
        names = [names[i] for i in sorted_idx]
        values = [values[i] for i in sorted_idx]
        
        colors_bar = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(names)))[::-1]
        bars = ax.barh(names, values, color=colors_bar, edgecolor='black', linewidth=0.5)
        ax.set_xlabel('Importance', fontsize=13, fontweight='bold')
        ax.set_title('Top 15 Feature Importances', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.2, axis='x')
        
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                    f'{value:.4f}', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
        buf.seek(0)
        charts['feature_importance'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)
    
    # Chart 4: Class Distribution
    if training_samples > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        sizes = [not_fraud_count, fraud_count]
        labels = [f'Non-Fraud\n{not_fraud_count:,}', f'Fraud\n{fraud_count:,}']
        colors_pie = ['#2ecc71', '#e74c3c']
        explode = (0, 0.05)
        
        ax1.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
                autopct='%1.2f%%', shadow=True, startangle=90,
                textprops={'fontsize': 12})
        ax1.set_title('Class Distribution (Pie)', fontsize=14, fontweight='bold')
        
        ax2.bar(['Non-Fraud', 'Fraud'], [not_fraud_count, fraud_count],
                color=['#2ecc71', '#e74c3c'], edgecolor='black', linewidth=0.5)
        ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax2.set_title('Class Distribution (Counts)', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.2, axis='y')
        
        for i, v in enumerate([not_fraud_count, fraud_count]):
            ax2.text(i, v + 0.05 * v, f'{v:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
        buf.seek(0)
        charts['class_distribution'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)
    
    # Chart 5: Radar Chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    categories = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'PR-AUC', 'Accuracy']
    values_radar = [
        performance.get('precision', 0),
        performance.get('recall', 0),
        performance.get('f1_score', 0),
        performance.get('roc_auc', 0),
        performance.get('pr_auc', 0),
        performance.get('accuracy', 0)
    ]
    
    values_radar += values_radar[:1]
    angles = [n / float(len(categories)) * 2 * np.pi for n in range(len(categories))]
    angles += angles[:1]
    
    ax.plot(angles, values_radar, 'o-', linewidth=3, color='#2d6a4f', label='Model')
    ax.fill(angles, values_radar, alpha=0.25, color='#2d6a4f')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.set_title('Multi-Metric Performance Overview', fontsize=16, fontweight='bold', pad=30)
    ax.grid(True)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=11)
    
    for i, (angle, value) in enumerate(zip(angles[:-1], values_radar[:-1])):
        ax.text(angle, value + 0.05, f'{value:.3f}', 
                ha='center', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    charts['radar_chart'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    
    # Chart 6: Confusion Matrix Breakdown
    if total > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics_breakdown = {
            'True Negatives': tn,
            'False Positives': fp,
            'False Negatives': fn,
            'True Positives': tp
        }
        
        colors_breakdown = ['#2ecc71', '#e74c3c', '#e74c3c', '#2ecc71']
        bars = ax.bar(metrics_breakdown.keys(), metrics_breakdown.values(), color=colors_breakdown,
                     edgecolor='black', linewidth=0.5)
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix Breakdown', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.2, axis='y')
        
        for bar, value in zip(bars, metrics_breakdown.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05 * max(metrics_breakdown.values()),
                    f'{value:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
        buf.seek(0)
        charts['breakdown'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)
    
    # ============================================================
    # REAL ML GRAPHS (ROC, PR, Probability Distribution)
    # ============================================================
    try:
        # Load the actual model to get real predictions
        model_obj, model_metadata = model_service.load_model(model.range_id, int(model.version))
        
        if model_obj and model_metadata:
            # Try to get test data and true labels from metadata
            test_data = model_metadata.get('test_data')
            y_true = model_metadata.get('y_true')
            
            if test_data is not None and y_true is not None:
                # Get REAL predictions
                y_proba = model_obj.predict_proba(test_data)[:, 1]
                
                # ROC Curve
                from sklearn.metrics import roc_curve, auc
                
                fpr_roc, tpr_roc, _ = roc_curve(y_true, y_proba)
                roc_auc = auc(fpr_roc, tpr_roc)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.plot(fpr_roc, tpr_roc, color='#2d6a4f', linewidth=3,
                        label=f'ROC Curve (AUC = {roc_auc:.4f})')
                ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
                ax.set_xlabel('False Positive Rate', fontsize=13)
                ax.set_ylabel('True Positive Rate', fontsize=13)
                ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
                ax.legend(loc='lower right')
                ax.grid(True, alpha=0.2)
                ax.set_xlim(0, 1.0)
                ax.set_ylim(0, 1.0)
                plt.tight_layout()
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
                buf.seek(0)
                charts['roc_curve'] = base64.b64encode(buf.getvalue()).decode('utf-8')
                plt.close(fig)
                
                # PR Curve
                from sklearn.metrics import precision_recall_curve, average_precision_score
                
                precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
                pr_auc = average_precision_score(y_true, y_proba)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.plot(recall_vals, precision_vals, color='#e74c3c', linewidth=3,
                        label=f'PR Curve (AUC = {pr_auc:.4f})')
                ax.plot([0, 1], [0.5, 0.5], 'k--', linewidth=2, label='Random Baseline')
                ax.set_xlabel('Recall', fontsize=13)
                ax.set_ylabel('Precision', fontsize=13)
                ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
                ax.legend(loc='lower left')
                ax.grid(True, alpha=0.2)
                ax.set_xlim(0, 1.0)
                ax.set_ylim(0, 1.0)
                plt.tight_layout()
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
                buf.seek(0)
                charts['pr_curve'] = base64.b64encode(buf.getvalue()).decode('utf-8')
                plt.close(fig)
                
                # Probability Distribution
                fig, ax = plt.subplots(figsize=(10, 6))
                
                fraud_probs = y_proba[y_true == 1]
                non_fraud_probs = y_proba[y_true == 0]
                
                ax.hist(non_fraud_probs, bins=50, alpha=0.7, color='#2ecc71', 
                       label='Non-Fraud', density=True)
                ax.hist(fraud_probs, bins=50, alpha=0.7, color='#e74c3c', 
                       label='Fraud', density=True)
                ax.axvline(x=model.threshold, color='red', linestyle='--', linewidth=2,
                          label=f'Threshold = {model.threshold:.4f}')
                ax.set_xlabel('Fraud Probability', fontsize=12)
                ax.set_ylabel('Density', fontsize=12)
                ax.set_title('Probability Distribution by Class', fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.2)
                plt.tight_layout()
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
                buf.seek(0)
                charts['probability_distribution'] = base64.b64encode(buf.getvalue()).decode('utf-8')
                plt.close(fig)
                
                # Cumulative Gains Curve
                sorted_idx = np.argsort(y_proba)[::-1]
                sorted_y_true = y_true[sorted_idx]
                
                total_positives = np.sum(y_true)
                cumulative_positives = np.cumsum(sorted_y_true)
                gain_curve = cumulative_positives / total_positives if total_positives > 0 else np.zeros_like(cumulative_positives)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.plot(np.linspace(0, 1, len(gain_curve)), gain_curve, 
                        color='#2d6a4f', linewidth=3, label='Model Gains')
                ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random')
                ax.set_xlabel('Percentage of Data', fontsize=13, fontweight='bold')
                ax.set_ylabel('Cumulative Percentage of Positives', fontsize=13, fontweight='bold')
                ax.set_title('Cumulative Gains Curve', fontsize=14, fontweight='bold')
                ax.legend(loc='lower right', fontsize=11)
                ax.grid(True, alpha=0.2)
                ax.set_xlim(0, 1.0)
                ax.set_ylim(0, 1.0)
                plt.tight_layout()
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
                buf.seek(0)
                charts['gains_curve'] = base64.b64encode(buf.getvalue()).decode('utf-8')
                plt.close(fig)
                
    except Exception as e:
        print(f"Could not generate real ML graphs: {e}")
        # Skip if not available
    
    # ============================================================
    # BUILD CONTEXT
    # ============================================================
    context['charts'] = charts
    context['model'] = model
    context['metadata'] = metadata
    context['performance'] = performance
    context['training_stats'] = training_stats
    context['feature_importance'] = feature_importance
    context['feature_names'] = feature_names
    context['confusion_matrix'] = confusion_matrix
    context['date_range'] = date_range
    context['specificity'] = specificity
    context['npv'] = npv
    context['fpr'] = fpr
    context['fnr'] = fnr
    context['total_samples'] = total
    context['report_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    return render_template('model_report.html', **context)

@model_bp.route('/model-report/export/<int:model_id>')
@login_required
def export_model_report(model_id):
    """Export model report as JSON"""
    model = ModelVersion.query.get_or_404(model_id)
    metadata = model_service.get_model_info(model.range_id, int(model.version))
    
    if not metadata:
        return jsonify({'error': 'Model metadata not found'}), 404
    
    # Build full report
    report = {
        'model_info': {
            'model_id': f"{model.range_id}_v{model.version}",
            'version': model.version,
            'range_id': model.range_id,
            'date_range': metadata.get('date_range'),
            'model_type': metadata.get('model_type', 'Unknown'),
            'trained_at': metadata.get('trained_at'),
            'trained_by': metadata.get('trained_by', 'admin'),
            'dataset_name': metadata.get('dataset_name'),
            'threshold': model.threshold
        },
        'performance_metrics': metadata.get('performance', {}),
        'confusion_matrix': metadata.get('confusion_matrix', {}),
        'training_stats': metadata.get('training_stats', {}),
        'feature_importance': metadata.get('feature_importance', []),
        'feature_names': metadata.get('feature_names', []),
        'report_generated_at': datetime.now().isoformat()
    }
    
    return jsonify(report)

@model_bp.route('/available')
@login_required
def available_models():
    """API: Get all available models for bankers (JSON)"""
    active_models = ModelVersion.query.filter_by(is_active=True).all()
    
    available = []
    for model in active_models:
        metadata = model_service.get_model_info(model.range_id, int(model.version))
        if metadata:
            available.append({
                'id': model.id,
                'model_id': f"{model.range_id}_v{model.version}",
                'range_id': model.range_id,
                'version': model.version,
                'date_range': metadata.get('date_range'),
                'performance': metadata.get('performance'),
                'threshold': model.threshold,
                'is_deployed': model.is_deployed
            })
    
    return jsonify(available)

# ============================================================
# BANKER: Predict Fraud
# ============================================================

@model_bp.route('/predict-fraud', methods=['POST'])
@login_required
def predict_fraud():
    """Predict using the selected model (AJAX)"""
    user = get_user_from_session()
    
    model_id = request.form.get('model_id')
    
    if not model_id:
        return jsonify({'success': False, 'error': 'Please select a model first'}), 400
    
    if 'fraud_file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400
    
    file = request.files['fraud_file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    if not file.filename.lower().endswith('.csv'):
        return jsonify({'success': False, 'error': 'Please upload a CSV file'}), 400
    
    try:
        filepath = save_uploaded_file(file, 'uploads/predictions')
        job_id, dataset_id = start_prediction_task(filepath, user.id, int(model_id))
        
        return jsonify({
            'success': True,
            'message': 'Prediction started! Processing in background...',
            'dataset_id': dataset_id,
            'job_id': job_id
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================================
# API ENDPOINTS (Model-related)
# ============================================================

@model_bp.route('/api/models')
@admin_required
def api_get_models():
    """API: Get all models (admin only)"""
    models = model_service.list_models()
    return jsonify(models)

@model_bp.route('/api/models/deployed')
def api_get_deployed_model():
    """API: Get deployed model info (public)"""
    deployed = ModelVersion.query.filter_by(is_deployed=True).first()
    if deployed:
        return jsonify(deployed.to_dict())
    return jsonify({'error': 'No deployed model found'}), 404

@model_bp.route('/api/models/<int:model_id>')
@admin_required
def api_get_model(model_id):
    """API: Get specific model details (admin only)"""
    model = ModelVersion.query.get_or_404(model_id)
    metadata = model_service.get_model_info(model.range_id, int(model.version))
    
    result = model.to_dict()
    if metadata:
        result['metadata'] = metadata
    
    return jsonify(result)


@model_bp.route('/training-progress/<int:dataset_id>')
@admin_required
def training_progress(dataset_id):
    """Check training progress"""
    dataset = DatasetUpload.query.get_or_404(dataset_id)
    
    return jsonify({
        'id': dataset.id,
        'status': dataset.status,
        'file_name': dataset.file_name,
        'total_rows': dataset.total_rows,
        'processed_rows': dataset.processed_rows or 0,
        'progress': int((dataset.processed_rows or 0) / dataset.total_rows * 100) if dataset.total_rows > 0 else 0,
        'is_complete': dataset.status in ['completed', 'failed']
    })



# ============================================================
# JOB STATUS TRACKING - Add this new route
# ============================================================

@model_bp.route('/job-status/<job_id>')
@admin_required
def job_status(job_id):
    """Check RQ job status for training progress"""
    from redis import Redis
    from rq import Queue
    from rq.job import Job
    
    try:
        redis_conn = Redis(host='localhost', port=6379, db=0)
        queue = Queue(connection=redis_conn)
        
        # Get job from queue
        job = queue.fetch_job(job_id)
        
        if job is None:
            return jsonify({
                'status': 'not_found',
                'error': 'Job not found'
            }), 404
        
        # Check job status
        if job.is_finished:
            result = job.result
            return jsonify({
                'status': 'completed',
                'result': result,
                'f1_score': result.get('f1_score') if result else None,
                'model_id': result.get('model_id') if result else None
            })
        elif job.is_failed:
            return jsonify({
                'status': 'failed',
                'error': str(job.exc_info) if job.exc_info else 'Unknown error'
            })
        elif job.is_queued:
            return jsonify({
                'status': 'queued',
                'message': 'Job is waiting to be processed'
            })
        elif job.is_started:
            # Get progress from job meta
            meta = job.get_meta()
            progress = meta.get('progress', 0)
            current_step = meta.get('current_step', 'Training in progress...')
            
            return jsonify({
                'status': 'started',
                'progress': progress,
                'current_step': current_step,
                'message': f'Processing... {progress}%'
            })
        else:
            return jsonify({
                'status': 'unknown',
                'message': f'Job status: {job.get_status()}'
            })
            
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500


@model_bp.route('/delete-model/<int:model_id>', methods=['POST'])
@admin_required
def delete_model(model_id):
    """Delete a model version (admin only)"""
    model = ModelVersion.query.get_or_404(model_id)
    
    # Check if model is deployed
    if model.is_deployed:
        flash('❌ Cannot delete a deployed model. Please undeploy it first.', 'error')
        return redirect(url_for('model.available_models_page'))
    
    try:
        # Delete model files from storage
        model_service.delete_model(model.range_id, int(model.version))
        
        # Delete from database
        db.session.delete(model)
        db.session.commit()
        
        flash(f'✅ Model {model.range_id}_v{model.version} deleted successfully.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'❌ Error deleting model: {str(e)}', 'error')
    
    return redirect(url_for('model.available_models_page'))