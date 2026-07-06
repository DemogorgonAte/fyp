from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import UserMixin

db = SQLAlchemy()

# ============================================================
# USER MODEL
# ============================================================

class User(UserMixin, db.Model):
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), default='banker')
    name = db.Column(db.String(100))
    department = db.Column(db.String(100))
    avatar = db.Column(db.String(200))
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    
    # Relationships
    dataset_uploads = db.relationship('DatasetUpload', backref='uploaded_by', lazy=True)
    predictions = db.relationship('FraudReport', backref='user', lazy=True)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def is_admin(self):
        return self.role == 'admin'
    
    def to_dict(self):
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'role': self.role,
            'name': self.name,
            'department': self.department,
            'avatar': self.avatar,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_login': self.last_login.isoformat() if self.last_login else None
        }

# ============================================================
# DATASET UPLOAD MODEL
# ============================================================

class DatasetUpload(db.Model):
    __tablename__ = 'dataset_uploads'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    file_name = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    upload_type = db.Column(db.String(20), nullable=False)  # 'training' or 'prediction'
    total_rows = db.Column(db.Integer, default=0)
    processed_rows = db.Column(db.Integer, default=0)
    fraud_count = db.Column(db.Integer, default=0)
    status = db.Column(db.String(20), default='pending')
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    processed_at = db.Column(db.DateTime)
    
    # Relationships
    transactions = db.relationship('Transaction', backref='dataset', lazy=True, cascade='all, delete-orphan')
    fraud_reports = db.relationship('FraudReport', backref='dataset', lazy=True)  # ← Only ONE relationship
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'user_name': self.uploaded_by.name if self.uploaded_by else None,
            'file_name': self.file_name,
            'upload_type': self.upload_type,
            'total_rows': self.total_rows,
            'processed_rows': self.processed_rows,
            'fraud_count': self.fraud_count,
            'status': self.status,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None,
            'processed_at': self.processed_at.isoformat() if self.processed_at else None
        }
    
    def __repr__(self):
        return f'<DatasetUpload {self.file_name} ({self.upload_type})>'

# ============================================================
# TRANSACTION MODEL
# ============================================================

class Transaction(db.Model):
    __tablename__ = 'transactions'
    
    id = db.Column(db.Integer, primary_key=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey('dataset_uploads.id'), nullable=False)
    
    # Original transaction fields
    trans_date_trans_time = db.Column(db.DateTime)
    cc_num = db.Column(db.String(50))
    merchant = db.Column(db.String(100))
    category = db.Column(db.String(50))
    amt = db.Column(db.Float)
    first = db.Column(db.String(50))
    last = db.Column(db.String(50))
    gender = db.Column(db.String(10))
    street = db.Column(db.String(100))
    city = db.Column(db.String(50))
    state = db.Column(db.String(20))
    zip = db.Column(db.Integer)
    lat = db.Column(db.Float)
    long = db.Column(db.Float)
    city_pop = db.Column(db.Integer)
    job = db.Column(db.String(100))
    dob = db.Column(db.DateTime)
    trans_num = db.Column(db.String(50))
    unix_time = db.Column(db.Integer)
    merch_lat = db.Column(db.Float)
    merch_long = db.Column(db.Float)
    
    # Prediction results (only for prediction datasets)
    fraud_probability = db.Column(db.Float, nullable=True)
    is_fraud_predicted = db.Column(db.Boolean, default=False)
    
    # Actual label (only for training datasets)
    is_fraud_actual = db.Column(db.Boolean, default=False)
    
    # Tracking
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        # Indexes for performance
        db.Index('idx_transactions_dataset_id', 'dataset_id'),
        db.Index('idx_transactions_date', 'trans_date_trans_time'),
        db.Index('idx_transactions_trans_num', 'trans_num'),
        db.Index('idx_transactions_cc_num', 'cc_num'),
        db.Index(
            'idx_transactions_dataset_date',
            'dataset_id',
            'trans_date_trans_time'
        )
    )

    def to_dict(self):
        return {
            'id': self.id,
            'dataset_id': self.dataset_id,
            'trans_date_trans_time': self.trans_date_trans_time.isoformat() if self.trans_date_trans_time else None,
            'cc_num': self.cc_num,
            'merchant': self.merchant,
            'category': self.category,
            'amt': self.amt,
            'first': self.first,
            'last': self.last,
            'gender': self.gender,
            'street': self.street,
            'city': self.city,
            'state': self.state,
            'zip': self.zip,
            'lat': self.lat,
            'long': self.long,
            'city_pop': self.city_pop,
            'job': self.job,
            'dob': self.dob.isoformat() if self.dob else None,
            'trans_num': self.trans_num,
            'unix_time': self.unix_time,
            'merch_lat': self.merch_lat,
            'merch_long': self.merch_long,
            'fraud_probability': self.fraud_probability,
            'is_fraud_predicted': self.is_fraud_predicted,
            'is_fraud_actual': self.is_fraud_actual,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def __repr__(self):
        return f'<Transaction {self.id} - {self.trans_num}>'

# ============================================================
# FRAUD REPORT MODEL
# ============================================================

class FraudReport(db.Model):
    __tablename__ = 'fraud_reports'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    dataset_id = db.Column(db.Integer, db.ForeignKey('dataset_uploads.id'))
    model_version_id = db.Column(db.Integer, db.ForeignKey('model_versions.id'))
    transaction_id = db.Column(db.Integer, db.ForeignKey('transactions.id'))
    
    total_transactions = db.Column(db.Integer)
    fraud_count = db.Column(db.Integer)
    fraud_probability = db.Column(db.Float)
    
    status = db.Column(db.String(20), default='pending')
    notes = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    reviewed_at = db.Column(db.DateTime)
    
    # Relationships - NO duplicate dataset relationship here
    # It's already defined in DatasetUpload model
    transaction = db.relationship('Transaction', backref='fraud_report', foreign_keys=[transaction_id])
    model_version = db.relationship('ModelVersion', backref='fraud_reports')
    # dataset relationship comes from DatasetUpload.fraud_reports backref
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'dataset_id': self.dataset_id,
            'model_version_id': self.model_version_id,
            'transaction_id': self.transaction_id,
            'total_transactions': self.total_transactions,
            'fraud_count': self.fraud_count,
            'fraud_probability': self.fraud_probability,
            'status': self.status,
            'notes': self.notes,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None
        }

# ============================================================
# MODEL VERSION
# ============================================================

class ModelVersion(db.Model):
    __tablename__ = 'model_versions'
    
    id = db.Column(db.Integer, primary_key=True)
    version = db.Column(db.String(20), nullable=False)
    range_id = db.Column(db.String(50), nullable=False)
    model_path = db.Column(db.String(255))
    metadata_path = db.Column(db.String(255))
    threshold = db.Column(db.Float, default=0.35)
    
    accuracy = db.Column(db.Float)
    precision = db.Column(db.Float)
    recall = db.Column(db.Float)
    f1_score = db.Column(db.Float)
    roc_auc = db.Column(db.Float)
    pr_auc = db.Column(db.Float)
    
    is_active = db.Column(db.Boolean, default=True)
    is_deployed = db.Column(db.Boolean, default=False)
    
    trained_at = db.Column(db.DateTime, default=datetime.utcnow)
    trained_by = db.Column(db.String(80))
    training_samples = db.Column(db.Integer)
    test_samples = db.Column(db.Integer)
    training_dataset_ids = db.Column(db.String(500))
    
    def to_dict(self):
        return {
            'id': self.id,
            'version': self.version,
            'range_id': self.range_id,
            'model_path': self.model_path,
            'threshold': self.threshold,
            'performance': {
                'accuracy': self.accuracy,
                'precision': self.precision,
                'recall': self.recall,
                'f1_score': self.f1_score,
                'roc_auc': self.roc_auc,
                'pr_auc': self.pr_auc
            },
            'is_active': self.is_active,
            'is_deployed': self.is_deployed,
            'trained_at': self.trained_at.isoformat() if self.trained_at else None,
            'trained_by': self.trained_by,
            'training_samples': self.training_samples,
            'test_samples': self.test_samples,
            'training_dataset_ids': self.training_dataset_ids
        }