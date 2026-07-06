from flask import Blueprint, redirect, url_for

# Create blueprints
auth_bp = Blueprint('auth', __name__, url_prefix='/auth')
main_bp = Blueprint('main', __name__)
admin_bp = Blueprint('admin', __name__, url_prefix='/admin')
model_bp = Blueprint('model', __name__, url_prefix='/models')
api_bp = Blueprint('api', __name__, url_prefix='/api')


@main_bp.route('/')
def root():
    from flask import session
    if 'user_id' in session:
        return redirect(url_for('main.dashboard'))
    return redirect(url_for('auth.login'))

# Import routes
from . import auth, main, admin, model, api

def init_routes(app):
    """Register all blueprints with the app"""
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(model_bp)
    app.register_blueprint(api_bp)