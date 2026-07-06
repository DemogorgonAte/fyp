from flask import render_template, request, redirect, url_for, flash, session, jsonify, make_response
from datetime import datetime
from models import db, User, FraudReport, ModelVersion, Transaction, DatasetUpload
from utils import login_required, admin_required, get_user_from_session, get_user_context
from . import main_bp
import math
import pandas as pd

@main_bp.route('/dashboard')
@login_required
def dashboard():
    """Main dashboard - shows stats and upload form"""
    user = get_user_from_session()
    context = get_user_context()    
    context['role'] = user.role
    context['active_page'] = 'dashboard'
    
    # Get stats for dashboard
    context['stats'] = {
        'predictions_today': FraudReport.query.filter(
            FraudReport.created_at >= datetime.utcnow().date()
        ).count(),
        'high_risk_count': FraudReport.query.filter(
            FraudReport.fraud_probability > 0.7
        ).count(),
        'ai_confidence': '99.4',
        'system_uptime': '100',
        'active_node': 'London-A12'
    }
    
    # Get active models for dropdown
    active_models = ModelVersion.query.filter_by(is_active=True).all()
    context['models'] = active_models
    
    return render_template('dashboard.html', **context)

@main_bp.route('/fraud-reports/<int:dataset_id>/export')
@login_required
def export_fraud_report_csv(dataset_id):
    """Export all transaction data with Risk Score and Prediction as CSV"""
    from datetime import datetime
    import io
    
    # Get dataset
    dataset = DatasetUpload.query.get_or_404(dataset_id)
    user = get_user_from_session()
    
    # Check permission
    if user.role != 'admin' and dataset.user_id != user.id:
        flash('You do not have permission to export this report.', 'error')
        return redirect(url_for('main.fraud_reports'))
    
    # Get filter parameters
    fraud_filter = request.args.get('fraud_filter', 'all')
    min_probability = request.args.get('min_probability', 0, type=float)
    sort_by = request.args.get('sort_by', 'probability')
    
    # Build query
    query = Transaction.query.filter_by(dataset_id=dataset_id)
    
    # Apply fraud filter
    if fraud_filter == 'fraud_only':
        query = query.filter(Transaction.is_fraud_predicted == 1)
    elif fraud_filter == 'clean_only':
        query = query.filter(Transaction.is_fraud_predicted == 0)
    
    # Apply probability filter
    if min_probability > 0:
        query = query.filter(Transaction.fraud_probability >= min_probability)
    
    # Apply sorting
    if sort_by == 'probability':
        query = query.order_by(Transaction.fraud_probability.desc().nullslast())
    else:
        query = query.order_by(Transaction.trans_date_trans_time.desc())
    
    # Get all transactions (no pagination for export)
    transactions = query.all()
    
    if not transactions:
        flash('No transactions found to export', 'error')
        return redirect(url_for('main.fraud_report_detail', dataset_id=dataset_id))
    
    # Convert to DataFrame with ALL fields
    data = []
    for t in transactions:
        row = {
            # All original transaction fields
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
            # Risk Score and Prediction
            'fraud_probability': t.fraud_probability,
            'is_fraud_predicted': t.is_fraud_predicted,
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Sort by fraud probability descending (highest first) if not already sorted
    if sort_by == 'probability':
        df = df.sort_values('fraud_probability', ascending=False)
    
    # Create CSV in memory
    output = io.StringIO()
    df.to_csv(output, index=False)
    csv_data = output.getvalue()
    output.close()
    
    # Create response
    response = make_response(csv_data)
    response.headers['Content-Type'] = 'text/csv'
    
    # Build filename with filter info
    filter_suffix = ""
    if fraud_filter == 'fraud_only':
        filter_suffix = "_fraud_only"
    elif fraud_filter == 'clean_only':
        filter_suffix = "_clean_only"
    
    if min_probability > 0:
        filter_suffix += f"_min{int(min_probability * 100)}"
    
    response.headers['Content-Disposition'] = (
        f'attachment; filename=fraud_report_{dataset_id}{filter_suffix}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )
    
    flash(f'✅ Exported {len(transactions):,} transactions with Risk Score and Prediction', 'success')
    return response

@main_bp.route('/fraud-reports')
@login_required
def fraud_reports():
    """View fraud reports - shows prediction datasets, bankers see their own, admin sees all"""
    user = get_user_from_session()
    context = get_user_context()
    context['role'] = user.role
    context['active_page'] = 'fraud_reports'
    
    # ============================================================
    # PAGINATION
    # ============================================================
    page = request.args.get('page', 1, type=int)
    per_page = 20
    
    # ============================================================
    # BUILD QUERY - Get prediction datasets only
    # ============================================================
    query = DatasetUpload.query.filter(
        DatasetUpload.upload_type == 'prediction',
        DatasetUpload.status == 'completed'  # Only completed predictions
    )
    
    # ✅ If not admin, only show user's own prediction datasets
    if user.role != 'admin':
        query = query.filter(DatasetUpload.user_id == user.id)
    
    # Order by newest first
    query = query.order_by(DatasetUpload.processed_at.desc().nullslast(), DatasetUpload.uploaded_at.desc())
    
    # Get total count
    total_count = query.count()
    
    # Calculate pagination
    total_pages = max(1, math.ceil(total_count / per_page))
    page = max(1, min(page, total_pages))
    offset = (page - 1) * per_page
    
    # Get paginated results
    datasets = query.limit(per_page).offset(offset).all()
    
    # ============================================================
    # ENRICH DATASETS WITH STATS AND USER INFO
    # ============================================================
    enriched_datasets = []
    for dataset in datasets:
        data = dataset.to_dict()
        
        # Get user info
        uploader = User.query.get(dataset.user_id)
        if uploader:
            data['user_name'] = uploader.username
            data['user_email'] = uploader.email
        
        # Get transaction stats for this dataset
        tx_query = Transaction.query.filter_by(dataset_id=dataset.id)
        
        # Total transactions
        data['total_transactions'] = tx_query.count()
        
        # Fraud count
        data['fraud_count'] = tx_query.filter(
            Transaction.is_fraud_predicted == 1
        ).count()
        
        # Fraud rate
        if data['total_transactions'] > 0:
            data['fraud_rate'] = (data['fraud_count'] / data['total_transactions']) * 100
        else:
            data['fraud_rate'] = 0
        
        # Get model info - try to find which model was used
        # Since Transaction doesn't have model_id, try to find from the dataset
        # or from the training dataset that was used
        data['model_name'] = 'Unknown'
        
        # Try to find ModelVersion that used this dataset for training
        # (if this dataset was used as training data for a model)
        model_version = ModelVersion.query.filter(
            ModelVersion.training_dataset_ids.like(f'%{dataset.id}%')
        ).first()
        if model_version:
            data['model_name'] = f"{model_version.range_id}_v{model_version.version}"
        else:
            # Try to find a model that might have been used for this prediction
            # Check if there's a model with matching date range
            if dataset.processed_at:
                # Find models trained around the same time
                model_version = ModelVersion.query.filter(
                    ModelVersion.trained_at <= dataset.processed_at
                ).order_by(ModelVersion.trained_at.desc()).first()
                if model_version:
                    data['model_name'] = f"{model_version.range_id}_v{model_version.version}"
        
        enriched_datasets.append(data)
    
    # ============================================================
    # GET FILTER OPTIONS (for admin)
    # ============================================================
    users = []
    if user.role == 'admin':
        # Get unique users who have prediction datasets
        user_ids = db.session.query(DatasetUpload.user_id).filter(
            DatasetUpload.upload_type == 'prediction',
            DatasetUpload.status == 'completed'
        ).distinct().all()
        user_ids = [u[0] for u in user_ids if u[0]]
        users = User.query.filter(User.id.in_(user_ids)).all() if user_ids else []
    
    models = ModelVersion.query.filter_by(is_active=True).all()
    
    # ============================================================
    # CONTEXT
    # ============================================================
    context['datasets'] = enriched_datasets
    context['models'] = models
    context['users'] = users
    context['total_count'] = total_count
    context['total_pages'] = total_pages
    context['current_page'] = page
    context['per_page'] = per_page
    context['has_prev'] = page > 1
    context['has_next'] = page < total_pages
    context['is_admin'] = user.role == 'admin'
    
    return render_template('fraud_reports.html', **context)


@main_bp.route('/fraud-reports/<int:dataset_id>')
@login_required
def fraud_report_detail(dataset_id):
    """View individual transactions within a prediction dataset"""
    user = get_user_from_session()
    context = get_user_context()
    context['role'] = user.role
    context['active_page'] = 'fraud_reports'
    
    # Get dataset
    dataset = DatasetUpload.query.get_or_404(dataset_id)
    
    # Check permission
    if user.role != 'admin' and dataset.user_id != user.id:
        flash('You do not have permission to view this report.', 'error')
        return redirect(url_for('main.fraud_reports'))
    
    # ============================================================
    # PAGINATION
    # ============================================================
    page = request.args.get('page', 1, type=int)
    per_page = 50
    
    # ============================================================
    # FILTERS
    # ============================================================
    fraud_filter = request.args.get('fraud_filter', 'all')  # all, fraud_only, clean_only
    min_probability = request.args.get('min_probability', 0, type=float)
    
    # ============================================================
    # BUILD QUERY
    # ============================================================
    query = Transaction.query.filter_by(dataset_id=dataset_id)
    
    # Apply fraud filter
    if fraud_filter == 'fraud_only':
        query = query.filter(Transaction.is_fraud_predicted == 1)
    elif fraud_filter == 'clean_only':
        query = query.filter(Transaction.is_fraud_predicted == 0)
    
    # Apply probability filter
    if min_probability > 0:
        query = query.filter(Transaction.fraud_probability >= min_probability)
    
    # Order by probability (highest first) or date
    sort_by = request.args.get('sort_by', 'probability')
    if sort_by == 'probability':
        query = query.order_by(Transaction.fraud_probability.desc().nullslast())
    else:
        query = query.order_by(Transaction.trans_date_trans_time.desc())
    
    # Get total count
    total_count = query.count()
    
    # Calculate pagination
    total_pages = max(1, math.ceil(total_count / per_page))
    page = max(1, min(page, total_pages))
    offset = (page - 1) * per_page
    
    # Get paginated results
    transactions = query.limit(per_page).offset(offset).all()
    
    # Convert to dict
    reports = [t.to_dict() for t in transactions]
    
    # Get model info - find which model was used
    model_name = 'Unknown'
    
    # Try to find ModelVersion that used this dataset for training
    model_version = ModelVersion.query.filter(
        ModelVersion.training_dataset_ids.like(f'%{dataset_id}%')
    ).first()
    if model_version:
        model_name = f"{model_version.range_id}_v{model_version.version}"
    else:
        # Try to find a model that might have been used for this prediction
        if dataset.processed_at:
            model_version = ModelVersion.query.filter(
                ModelVersion.trained_at <= dataset.processed_at
            ).order_by(ModelVersion.trained_at.desc()).first()
            if model_version:
                model_name = f"{model_version.range_id}_v{model_version.version}"
    
    # Get dataset stats
    total_tx = Transaction.query.filter_by(dataset_id=dataset_id).count()
    fraud_tx = Transaction.query.filter_by(
        dataset_id=dataset_id,
        is_fraud_predicted=1
    ).count()
    
    # ============================================================
    # CONTEXT
    # ============================================================
    context['dataset'] = dataset.to_dict()
    context['dataset_id'] = dataset_id
    context['reports'] = reports
    context['model_name'] = model_name
    context['total_transactions'] = total_tx
    context['fraud_count'] = fraud_tx
    context['fraud_rate'] = (fraud_tx / total_tx * 100) if total_tx > 0 else 0
    context['total_count'] = total_count
    context['total_pages'] = total_pages
    context['current_page'] = page
    context['per_page'] = per_page
    context['has_prev'] = page > 1
    context['has_next'] = page < total_pages
    context['fraud_filter'] = fraud_filter
    context['min_probability'] = min_probability
    context['sort_by'] = sort_by
    context['is_admin'] = user.role == 'admin'
    
    return render_template('fraud_report_detail.html', **context)


@main_bp.route('/settings')
@login_required
def settings():
    """User settings page"""
    context = get_user_context()
    user = get_user_from_session()
    context['role'] = user.role
    context['active_page'] = 'settings'
    context['user'] = user.to_dict()
    return render_template('settings.html', **context)