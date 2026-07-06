from flask import Blueprint

# Create the blueprint
admin_bp = Blueprint('admin', __name__, url_prefix='/admin')

# Import the actual routes
from . import user_management   # This loads all @admin_bp.route() decorators