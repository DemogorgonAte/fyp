from flask import render_template, request, redirect, url_for, flash, session, jsonify, make_response
from datetime import datetime
from models import db, User
from utils import admin_required, login_required, get_user_from_session, get_user_context
from . import admin_bp
import re

# ============================================================
# USER MANAGEMENT - ADMIN ONLY
# ============================================================

@admin_bp.route('/user-management')
@admin_required
def user_management():
    """User management page - Admin only"""
    context = get_user_context()
    context['active_page'] = 'user_management'
    context['role'] = 'admin'
    
    # Get all users
    users = User.query.order_by(User.created_at.desc()).all()
    context['users'] = [u.to_dict() for u in users]
    
    return render_template('user_management.html', **context)


@admin_bp.route('/api/users', methods=['GET'])
@admin_required
def api_get_users():
    """API: Get all users"""
    users = User.query.all()
    return jsonify([u.to_dict() for u in users])


@admin_bp.route('/api/users/<int:user_id>', methods=['GET'])
@admin_required
def api_get_user(user_id):
    """API: Get single user"""
    user = User.query.get_or_404(user_id)
    return jsonify(user.to_dict())


@admin_bp.route('/api/users', methods=['POST'])
@admin_required
def api_create_user():
    """API: Create new user"""
    try:
        data = request.get_json()
        
        # Validate required fields
        if not data.get('username'):
            return jsonify({'error': 'Username is required'}), 400
        if not data.get('email'):
            return jsonify({'error': 'Email is required'}), 400
        if not data.get('password'):
            return jsonify({'error': 'Password is required'}), 400
        
        # Check if username exists
        if User.query.filter_by(username=data['username']).first():
            return jsonify({'error': 'Username already exists'}), 400
        
        # Check if email exists
        if User.query.filter_by(email=data['email']).first():
            return jsonify({'error': 'Email already exists'}), 400
        
        # Create user
        user = User(
            username=data['username'],
            email=data['email'],
            name=data.get('name', ''),
            role=data.get('role', 'banker'),
            department=data.get('department', ''),
            is_active=data.get('is_active', True)
        )
        user.set_password(data['password'])
        
        db.session.add(user)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'User {user.username} created successfully',
            'user': user.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@admin_bp.route('/api/users/<int:user_id>', methods=['PUT'])
@admin_required
def api_update_user(user_id):
    """API: Update user"""
    try:
        user = User.query.get_or_404(user_id)
        data = request.get_json()
        
        # Update fields
        if 'username' in data and data['username']:
            # Check if username taken
            existing = User.query.filter(
                User.username == data['username'],
                User.id != user_id
            ).first()
            if existing:
                return jsonify({'error': 'Username already taken'}), 400
            user.username = data['username']
        
        if 'email' in data and data['email']:
            # Check if email taken
            existing = User.query.filter(
                User.email == data['email'],
                User.id != user_id
            ).first()
            if existing:
                return jsonify({'error': 'Email already taken'}), 400
            user.email = data['email']
        
        if 'name' in data:
            user.name = data['name']
        
        if 'role' in data:
            # Prevent changing own role from admin
            current_user = get_user_from_session()
            if current_user.id == user_id and data['role'] != user.role:
                return jsonify({'error': 'Cannot change your own role'}), 400
            user.role = data['role']
        
        if 'department' in data:
            user.department = data['department']
        
        if 'is_active' in data:
            # Prevent deactivating own account
            current_user = get_user_from_session()
            if current_user.id == user_id and data['is_active'] == False:
                return jsonify({'error': 'Cannot deactivate your own account'}), 400
            user.is_active = data['is_active']
        
        if 'password' in data and data['password']:
            user.set_password(data['password'])
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'User {user.username} updated successfully',
            'user': user.to_dict()
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@admin_bp.route('/api/users/<int:user_id>', methods=['DELETE'])
@admin_required
def api_delete_user(user_id):
    """API: Delete user"""
    try:
        user = User.query.get_or_404(user_id)
        
        # Prevent deleting own account
        current_user = get_user_from_session()
        if current_user.id == user_id:
            return jsonify({'error': 'Cannot delete your own account'}), 400
        
        username = user.username
        db.session.delete(user)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'User {username} deleted successfully'
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@admin_bp.route('/api/users/<int:user_id>/toggle-status', methods=['POST'])
@admin_required
def api_toggle_user_status(user_id):
    """API: Toggle user active status"""
    try:
        user = User.query.get_or_404(user_id)
        
        # Prevent toggling own status
        current_user = get_user_from_session()
        if current_user.id == user_id:
            return jsonify({'error': 'Cannot change your own status'}), 400
        
        user.is_active = not user.is_active
        db.session.commit()
        
        status = 'activated' if user.is_active else 'deactivated'
        return jsonify({
            'success': True,
            'message': f'User {user.username} {status} successfully',
            'is_active': user.is_active
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500