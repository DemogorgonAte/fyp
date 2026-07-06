from flask import Flask
from config import DevelopmentConfig
from models import db
from routes import init_routes
from services.model_service import model_service
from datetime import datetime

def create_app(config_class=DevelopmentConfig):
    """Application factory pattern"""
    app = Flask(__name__)
    app.config.from_object(config_class)
    
    # Initialize extensions
    db.init_app(app)
    
    # Initialize routes
    init_routes(app)
    

    # ============================================================
    # Register template filters
    # ============================================================

    @app.template_filter('format_number')
    def format_number(value):
        """Format large numbers with commas"""
        if value is None:
            return '0'
        try:
            return f"{int(value):,}"
        except (ValueError, TypeError):
            return str(value)
        
    @app.template_filter('format_datetime')
    def format_datetime(value):
        """Format datetime for display"""
        if value is None:
            return 'N/A'
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except:
                return value
        if isinstance(value, datetime):
            return value.strftime('%Y-%m-%d %H:%M')
        return str(value)
    
    # Create tables if they don't exist
    with app.app_context():
        db.create_all()
        
        # Create default users if they don't exist
        from models import User
        if not User.query.filter_by(username='admin').first():
            admin = User(
                username='admin',
                email='admin@fraud-detection.com',
                role='admin',
                name='Jonathan Sterling',
                department='Risk Compliance',
                avatar='https://ui-avatars.com/api/?name=Jonathan+Sterling&background=random&size=80',
                is_active=True
            )
            admin.set_password('admin123')
            db.session.add(admin)
            
            banker = User(
                username='banker',
                email='banker@fraud-detection.com',
                role='banker',
                name='Sarah Chen',
                department='Transaction Analysis',
                avatar='https://ui-avatars.com/api/?name=Sarah+Chen&background=random&size=80',
                is_active=True
            )
            banker.set_password('banker123')
            db.session.add(banker)
            
            db.session.commit()
            print("✅ Default users created: admin/admin123, banker/banker123")
    
    # Check for models
    try:
        index = model_service.get_index()
        if index['models']:
            print(f"✅ {len(index['models'])} model(s) found in storage")

    except Exception as e:
        print(f"⚠️ Could not check models: {e}")
    
    return app

# Create the app instance
app = create_app()

if __name__ == '__main__':
    app.run(debug=True)