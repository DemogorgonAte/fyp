from flask import render_template, request, redirect, url_for, flash, session
from datetime import datetime
from models import db, User
from . import auth_bp

@auth_bp.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('main.dashboard'))
    return redirect(url_for('auth.login'))

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password) and user.is_active:
            session['user_id'] = user.id
            session['user_role'] = user.role
            session['username'] = user.username
            session['user_name'] = user.name
            user.last_login = datetime.utcnow()
            db.session.commit()
            
            flash(f'Welcome back, {user.name or user.username}!', 'success')
            
            if user.role == 'admin':
                return redirect(url_for('model.training'))
            return redirect(url_for('main.dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    """Register new user"""
    if request.method == 'POST':
        name = request.form.get('name')
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if not all([name, username, email, password]):
            flash('❌ All fields are required', 'error')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('❌ Passwords do not match', 'error')
            return render_template('register.html')
        
        if len(password) < 6:
            flash('❌ Password must be at least 6 characters', 'error')
            return render_template('register.html')
        
        # Check if username exists
        if User.query.filter_by(username=username).first():
            flash('❌ Username already taken', 'error')
            return render_template('register.html')
        
        # Check if email exists
        if User.query.filter_by(email=email).first():
            flash('❌ Email already registered', 'error')
            return render_template('register.html')
        
        # Create new user (default role is banker)
        new_user = User(
            name=name,
            username=username,
            email=email,
            role='banker',  # Default role
            is_active=True
        )
        new_user.set_password(password)
        
        db.session.add(new_user)
        db.session.commit()
        
        flash('✅ Account created successfully! Please login.', 'success')
        return redirect(url_for('auth.login'))
    
    return render_template('register.html')

@auth_bp.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('auth.login'))