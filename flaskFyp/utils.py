import os
import json
import joblib
import pandas as pd
from datetime import datetime
from flask import session, flash, redirect, url_for, request
from functools import wraps
from werkzeug.utils import secure_filename

def get_user_context():
    """Get user data for templates"""
    user = get_user_from_session()
    if user:
        return {
            'user_name': user.name or user.username,
            'user_avatar': user.avatar or f'https://ui-avatars.com/api/?name={user.username}&background=random&size=80',
            'user_role': user.role,
            'department': user.department or 'Risk Compliance',
            'last_login': user.last_login.strftime('%B %d, %Y at %I:%M %p') if user.last_login else 'Today, 08:42 AM',
            'session_risk': 'Low Confidence'
        }
    return {
        'user_name': 'Guest',
        'user_avatar': 'https://ui-avatars.com/api/?name=Guest&background=random&size=80',
        'user_role': 'guest',
        'department': 'Unknown',
        'last_login': 'Never',
        'session_risk': 'Unknown'
    }

def get_user_from_session():
    """Get current user from session"""
    from models import User
    user_id = session.get('user_id')
    if user_id:
        return User.query.get(user_id)
    return None

def login_required(f):
    """Decorator to require login"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in first.', 'error')
            return redirect(url_for('auth.login'))  # ← Updated to use blueprint
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    """Decorator to require admin role"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in first.', 'error')
            return redirect(url_for('auth.login'))
        user = get_user_from_session()
        if not user or user.role != 'admin':
            flash('Admin access required.', 'error')
            return redirect(url_for('main.dashboard'))
        return f(*args, **kwargs)
    return decorated_function

def save_uploaded_file(file, upload_folder='uploads'):
    """Save an uploaded file securely"""
    if not file:
        return None
    
    # Create upload folder if it doesn't exist
    os.makedirs(upload_folder, exist_ok=True)
    
    filename = secure_filename(file.filename)
    # Add timestamp to avoid collisions
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    name, ext = os.path.splitext(filename)
    new_filename = f"{name}_{timestamp}{ext}"
    
    filepath = os.path.join(upload_folder, new_filename)
    file.save(filepath)
    
    return filepath

def allowed_file(filename, allowed_extensions={'csv'}):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def get_deployed_model():
    """Get the deployed/production model"""
    from models import ModelVersion
    from services.model_service import model_service
    
    model_entry = ModelVersion.query.filter_by(is_deployed=True).first()
    if not model_entry:
        # If no deployed model, get any active model
        model_entry = ModelVersion.query.filter_by(is_active=True).first()
    
    if not model_entry:
        return None, None, None
    
    model, metadata = model_service.load_model(
        model_entry.range_id, 
        int(model_entry.version)
    )
    
    return model, model_entry, metadata