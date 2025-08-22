from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON, Boolean
from sqlalchemy.sql import func
from .db import Base

class Analysis(Base):
    __tablename__ = "analyses"
    id = Column(Integer, primary_key=True, index=True)
    ts = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    text = Column(Text, nullable=False)
    image_path = Column(String, nullable=True)
    url = Column(String, nullable=True)

    # fake/real
    fake_prob = Column(Float)        # P(fake)
    fake_label = Column(String)

    # informative/humanitarian/damage top labels + scores
    info_label = Column(String); info_score = Column(Float)
    hum_label  = Column(String); hum_score  = Column(Float)
    dam_label  = Column(String); dam_score  = Column(Float)

    # credibility
    source_domain = Column(String)   # parsed from url (if any)
    cred_score = Column(Float)       # 0..100

    # raw json for debugging
    raw = Column(JSON)

class AlertRule(Base):
    __tablename__ = "alert_rules"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    # criteria (any empty/None is ignored)
    must_contain = Column(String)       # comma-separated keywords
    min_fake_prob = Column(Float)       # trigger if >=
    disaster_contains = Column(String)  # e.g., "flood,earthquake"
    min_disaster_conf = Column(Float)
    region = Column(String)             # "lat1,lon1,lat2,lon2" (optional, future)
    active = Column(Boolean, default=True)

    # delivery
    channel = Column(String, default="webhook")  # "email" | "webhook"
    target  = Column(String)  # email address or webhook URL

class SourceRep(Base):
    __tablename__ = "source_rep"
    domain = Column(String, primary_key=True)  # e.g. "example.com"
    reputation = Column(Float, default=50.0)   # 0..100, higher = more trusted
