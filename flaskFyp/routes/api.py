from flask import jsonify, request
from models import db, User, FraudReport
from utils import admin_required, login_required, get_user_from_session
from . import api_bp
from datetime import datetime


@api_bp.route('/users', methods=['GET'])
@admin_required
def get_users():
    """API endpoint to get all users"""
    users = User.query.all()
    return jsonify([u.to_dict() for u in users])

@api_bp.route('/users/<int:user_id>', methods=['GET'])
@admin_required
def get_user(user_id):
    """API endpoint to get a specific user"""
    user = User.query.get_or_404(user_id)
    return jsonify(user.to_dict())

@api_bp.route('/users', methods=['POST'])
@admin_required
def create_user():
    """API endpoint to create a new user"""
    data = request.get_json()
    
    if User.query.filter_by(username=data.get('username')).first():
        return jsonify({'error': 'Username already exists'}), 400
    
    if User.query.filter_by(email=data.get('email')).first():
        return jsonify({'error': 'Email already exists'}), 400
    
    user = User(
        username=data.get('username'),
        email=data.get('email'),
        role=data.get('role', 'banker'),
        name=data.get('name'),
        department=data.get('department'),
        avatar=data.get('avatar'),
        is_active=data.get('is_active', True)
    )
    user.set_password(data.get('password', 'password123'))
    
    db.session.add(user)
    db.session.commit()
    
    return jsonify(user.to_dict()), 201

@api_bp.route('/reports', methods=['GET'])
@login_required
def get_reports():
    """API endpoint to get fraud reports"""
    user = get_user_from_session()
    if user.role == 'admin':
        reports = FraudReport.query.order_by(FraudReport.created_at.desc()).limit(100).all()
    else:
        reports = FraudReport.query.filter_by(user_id=user.id).order_by(FraudReport.created_at.desc()).limit(100).all()
    
    return jsonify([r.to_dict() for r in reports])

@api_bp.route('/reports/<int:report_id>', methods=['GET'])
@login_required
def get_report(report_id):
    """API endpoint to get a specific fraud report"""
    report = FraudReport.query.get_or_404(report_id)
    user = get_user_from_session()
    
    # Check permission
    if user.role != 'admin' and report.user_id != user.id:
        return jsonify({'error': 'Unauthorized'}), 403
    
    return jsonify(report.to_dict())

@api_bp.route('/reports/<int:report_id>', methods=['PUT'])
@login_required
def update_report(report_id):
    """API endpoint to update a fraud report status"""
    report = FraudReport.query.get_or_404(report_id)
    user = get_user_from_session()
    
    # Check permission
    if user.role != 'admin' and report.user_id != user.id:
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.get_json()
    
    if 'status' in data:
        report.status = data['status']
        report.reviewed_at = datetime.utcnow()
    
    if 'notes' in data:
        report.notes = data['notes']
    
    db.session.commit()
    
    return jsonify(report.to_dict())