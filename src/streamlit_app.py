"""
PPE Detection System - Streamlit Web Interface
Production-ready deployment with multi-page support
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import tempfile
import logging
import sys
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import PPEDetector
from src.video_processor import VideoProcessor

# ============================================================================
# CONFIGURATION
# ============================================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="PPE Detection System",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        padding: 0.5rem;
    }
    .compliant {
        color: #2ca02c;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .violation {
        color: #d62728;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .stat-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# INITIALIZATION
# ============================================================================

@st.cache_resource
def load_models():
    """Load models (cached)"""
    try:
        base_dir = Path(__file__).resolve().parents[1]
        model_path = base_dir / 'models' / 'production' / 'best.pt'

        if not model_path.exists():
            st.error(f"❌ Model not found at: {model_path}")
            st.stop()

        detector = PPEDetector(str(model_path), conf_threshold=0.5)

        video_processor = VideoProcessor(
            model_path=str(model_path),
            conf_threshold=0.5,
            process_every_n_frames=2,
            output_video=True,
            save_violations=True,
            base_dir=str(base_dir)
        )

        return detector, video_processor, base_dir

    except Exception as e:
        st.error(f"❌ Failed to load models: {e}")
        st.stop()


# Load models
detector, video_processor, BASE_DIR = load_models()

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def process_uploaded_image(uploaded_file):
    """Convert uploaded file to OpenCV image"""
    try:
        # Read file
        file_bytes = uploaded_file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Failed to decode image")

        return image

    except Exception as e:
        st.error(f"❌ Error loading image: {e}")
        return None


def display_compliance_metrics(compliance):
    """Display compliance metrics in columns"""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("👷 Persons", compliance['total_persons'])

    with col2:
        st.metric("🪖 Helmets", compliance['helmets_detected'])

    with col3:
        st.metric("🦺 Vests", compliance['vests_detected'])

    with col4:
        st.metric("😷 Masks", compliance['masks_detected'])


def create_detection_chart(detections):
    """Create bar chart of detected objects"""
    if not detections:
        return None

    # Count each class
    class_counts = {}
    for det in detections:
        cls = det['class']
        class_counts[cls] = class_counts.get(cls, 0) + 1

    df = pd.DataFrame({
        'Class': list(class_counts.keys()),
        'Count': list(class_counts.values())
    })

    fig = px.bar(
        df, x='Class', y='Count',
        title='Detected Objects',
        color='Count',
        color_continuous_scale='viridis'
    )

    return fig


def create_confidence_chart(detections):
    """Create confidence distribution chart"""
    if not detections:
        return None

    df = pd.DataFrame(detections)

    fig = px.box(
        df, x='class', y='confidence',
        title='Confidence Distribution by Class',
        color='class'
    )

    return fig

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("## 🦺 PPE Detection")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Home", "📷 Image Detection", "🎥 Video Processing",
         "📊 Analytics", "ℹ️ About"]
    )

    st.markdown("---")

    # Settings
    st.markdown("### ⚙️ Settings")

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Lower values detect more objects but may have false positives"
    )

    # Update detector confidence
    detector.conf_threshold = conf_threshold
    video_processor.detector.conf_threshold = conf_threshold

    st.markdown("---")
    st.markdown("### 📈 Model Info")
    st.info(f"""
    **Model:** YOLOv8 Nano  
    **Classes:** 6  
    **mAP@0.5:** 83.26%  
    **FPS:** ~30-50
    """)

# ============================================================================
# PAGE: HOME
# ============================================================================

if page == "🏠 Home":
    st.markdown('<p class="main-header">🦺 PPE Detection System</p>',
                unsafe_allow_html=True)

    st.markdown("""
    ### Welcome to the Automated Safety Compliance Monitoring System
    
    This AI-powered system detects and verifies Personal Protective Equipment (PPE) 
    to ensure workplace safety compliance.
    """)

    # Feature cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="stat-box">
            <h3>📷 Image Analysis</h3>
            <p>Upload images for instant PPE detection and compliance checking</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-box">
            <h3>🎥 Video Processing</h3>
            <p>Process video files with frame-by-frame violation tracking</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-box">
            <h3>📊 Analytics</h3>
            <p>View detailed statistics and compliance reports</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Quick start guide
    st.markdown("### 🚀 Quick Start")

    st.markdown("""
    1. **Image Detection:** Upload a single image → Get instant results
    2. **Video Processing:** Upload video → Get processed video + detailed report
    3. **Analytics:** View historical data and trends
    
    #### Detected PPE Items:
    - 🪖 **Helmets / Hard Hats**
    - 🦺 **Safety Vests**
    - 😷 **Face Masks**
    - 🥽 **Safety Goggles**
    - 🧤 **Protective Gloves**
    - 👷 **Personnel Detection**
    """)

    # System status
    st.markdown("---")
    st.markdown("### 🔧 System Status")

    status_col1, status_col2, status_col3 = st.columns(3)

    with status_col1:
        st.success("✅ Model Loaded")

    with status_col2:
        st.success("✅ System Ready")

    with status_col3:
        st.info(f"⚙️ Confidence: {conf_threshold}")

# ============================================================================
# PAGE: IMAGE DETECTION
# ============================================================================

elif page == "📷 Image Detection":
    st.markdown('<p class="sub-header">📷 Image Detection</p>',
                unsafe_allow_html=True)

    st.markdown("Upload an image to detect PPE and check compliance")

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['jpg', 'jpeg', 'png', 'bmp', 'webp'],
        help="Supported formats: JPG, PNG, BMP, WEBP"
    )

    # Example images
    with st.expander("📁 Try Example Images"):
        example_dir = BASE_DIR / 'data' / 'test_images'
        if example_dir.exists():
            example_files = list(example_dir.glob('*.jpg'))
            if example_files:
                selected_example = st.selectbox(
                    "Select example",
                    example_files,
                    format_func=lambda x: x.name
                )
                if st.button("Load Example"):
                    uploaded_file = selected_example

    if uploaded_file is not None:
        # Load image
        if isinstance(uploaded_file, Path):
            image = cv2.imread(str(uploaded_file))
        else:
            image = process_uploaded_image(uploaded_file)

        if image is not None:
            # Display original
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Original Image")
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                        use_column_width=True)

            # Process
            with st.spinner('🔍 Detecting PPE...'):
                start_time = datetime.now()

                detections = detector.detect(image)
                compliance = detector.check_compliance(detections)
                annotated = detector.draw_detections(image, detections, compliance)

                inference_time = (datetime.now() - start_time).total_seconds()

            with col2:
                st.markdown("#### Detection Results")
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        use_column_width=True)

            # Results
            st.markdown("---")
            st.markdown("### 📊 Results")

            # Compliance status
            if compliance['is_compliant']:
                st.markdown(
                    '<p class="compliant">✅ COMPLIANT - All required PPE detected!</p>',
                    unsafe_allow_html=True
                )
            else:
                missing = ", ".join(compliance['missing_ppe'])
                st.markdown(
                    f'<p class="violation">⚠️ VIOLATION - Missing: {missing}</p>',
                    unsafe_allow_html=True
                )

            # Metrics
            display_compliance_metrics(compliance)

            # Detection details
            st.markdown("### 🔍 Detection Details")

            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown(f"**Total Detections:** {len(detections)}")
                st.markdown(f"**Inference Time:** {inference_time*1000:.2f} ms")

                # Detection table
                if detections:
                    df = pd.DataFrame([
                        {
                            'Class': d['class'],
                            'Confidence': f"{d['confidence']:.2%}",
                            'BBox': str(d['bbox'])
                        }
                        for d in detections
                    ])
                    st.dataframe(df, use_container_width=True)

            with col2:
                # Chart
                fig = create_detection_chart(detections)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

            # Download results
            st.markdown("---")
            st.markdown("### 💾 Download")

            col1, col2 = st.columns(2)

            with col1:
                # Save annotated image
                _, buffer = cv2.imencode('.jpg', annotated)
                st.download_button(
                    "📥 Download Annotated Image",
                    data=buffer.tobytes(),
                    file_name=f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
                    mime="image/jpeg"
                )

            with col2:
                # Save JSON report
                report = {
                    'timestamp': datetime.now().isoformat(),
                    'detections': detections,
                    'compliance': compliance,
                    'inference_time_ms': round(inference_time * 1000, 2)
                }
                st.download_button(
                    "📄 Download JSON Report",
                    data=json.dumps(report, indent=2),
                    file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )

# ============================================================================
# PAGE: VIDEO PROCESSING
# ============================================================================

elif page == "🎥 Video Processing":
    st.markdown('<p class="sub-header">🎥 Video Processing</p>',
                unsafe_allow_html=True)

    st.markdown("Upload a video to analyze PPE compliance over time")

    st.warning("⚠️ **Note:** Video processing can take time. A 10-second video may take 30-60 seconds.")

    # File uploader
    uploaded_video = st.file_uploader(
        "Choose a video...",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Supported formats: MP4, AVI, MOV, MKV"
    )

    # Processing options
    with st.expander("⚙️ Processing Options"):
        process_every_n = st.slider(
            "Process every N frames (1 = all frames)",
            min_value=1,
            max_value=10,
            value=2,
            help="Higher values = faster processing but may miss violations"
        )

        save_violations = st.checkbox("Save violation frames", value=True)

        violation_threshold = st.number_input(
            "Violation frame threshold",
            min_value=1,
            max_value=30,
            value=5,
            help="Minimum consecutive frames to count as violation"
        )

    if uploaded_video is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_video.read())
            tmp_path = tmp_file.name

        if st.button("🎬 Process Video", type="primary"):
            try:
                # Update settings
                video_processor.process_every_n_frames = process_every_n
                video_processor.save_violations = save_violations

                # Progress
                progress_bar = st.progress(0)
                status_text = st.empty()

                status_text.text("🎬 Processing video...")

                # Process
                output_dir = BASE_DIR / 'outputs' / 'streamlit_videos'
                output_dir.mkdir(parents=True, exist_ok=True)

                report = video_processor.process_video(
                    tmp_path,
                    output_dir=str(output_dir),
                    violation_threshold=violation_threshold
                )

                progress_bar.progress(100)
                status_text.text("✅ Processing complete!")

                # Display results
                st.markdown("---")
                st.markdown("### 📊 Video Analysis Results")

                # Summary metrics
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "Total Violations",
                        report['violations']['total_violations']
                    )

                with col2:
                    duration = report['video_info']['duration_seconds']
                    st.metric("Duration", f"{duration:.1f}s")

                with col3:
                    compliance_pct = report['compliance_summary']['compliant_percentage']
                    st.metric("Compliance Rate", f"{compliance_pct:.1f}%")

                with col4:
                    avg_fps = report['processing_info']['average_fps']
                    st.metric("Processing FPS", f"{avg_fps:.1f}")

                # Violation breakdown
                st.markdown("### ⚠️ Violation Breakdown")

                severity_counts = report['violations']['violations_by_severity']

                if sum(severity_counts.values()) > 0:
                    # Create pie chart
                    fig = go.Figure(data=[go.Pie(
                        labels=list(severity_counts.keys()),
                        values=list(severity_counts.values()),
                        hole=.3
                    )])
                    fig.update_layout(title="Violations by Severity")
                    st.plotly_chart(fig, use_container_width=True)

                    # Violation details table
                    if report['violations']['details']:
                        st.markdown("#### Detailed Violations")

                        violation_data = []
                        for v in report['violations']['details']:
                            violation_data.append({
                                'Start Frame': v['start_frame'],
                                'Duration (s)': f"{v.get('duration', 0):.2f}",
                                'Severity': v['frames'][0]['severity'] if v['frames'] else 'N/A',
                                'Missing PPE': ', '.join(v['frames'][0]['missing_ppe']) if v['frames'] else 'N/A'
                            })

                        df_violations = pd.DataFrame(violation_data)
                        st.dataframe(df_violations, use_container_width=True)
                else:
                    st.success("✅ No violations detected! Excellent compliance.")

                # Processed video
                st.markdown("---")
                st.markdown("### 🎥 Processed Video")

                output_video_path = report.get('_internal', {}).get('output_video_path')

                if output_video_path and Path(output_video_path).exists():
                    with open(output_video_path, 'rb') as video_file:
                        video_bytes = video_file.read()
                        st.video(video_bytes)

                    # Download button
                    st.download_button(
                        "📥 Download Processed Video",
                        data=video_bytes,
                        file_name=f"processed_{uploaded_video.name}",
                        mime="video/mp4"
                    )
                else:
                    st.warning("⚠️ Processed video not available")

                # Full report download
                st.markdown("---")
                st.markdown("### 📄 Full Report")

                col1, col2 = st.columns(2)

                with col1:
                    # JSON report
                    report_copy = report.copy()
                    report_copy.pop('_internal', None)  # Remove internal paths

                    st.download_button(
                        "📄 Download JSON Report",
                        data=json.dumps(report_copy, indent=2),
                        file_name=f"video_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )

                with col2:
                    # Show report preview
                    with st.expander("👁️ View Report"):
                        st.json(report_copy)

            except Exception as e:
                st.error(f"❌ Error processing video: {e}")
                logger.exception("Video processing error")

            finally:
                # Clean up temp file
                try:
                    Path(tmp_path).unlink()
                except:
                    pass

# ============================================================================
# PAGE: ANALYTICS
# ============================================================================

elif page == "📊 Analytics":
    st.markdown('<p class="sub-header">📊 Analytics Dashboard</p>',
                unsafe_allow_html=True)

    st.markdown("View historical detection data and trends")

    # Check for reports
    reports_dir = BASE_DIR / 'outputs' / 'streamlit_videos'

    if not reports_dir.exists():
        st.info("ℹ️ No data available yet. Process some videos to see analytics.")
    else:
        # Find all JSON reports
        report_files = list(reports_dir.glob('*_report.json'))

        if not report_files:
            st.info("ℹ️ No reports found. Process videos to generate data.")
        else:
            st.success(f"📁 Found {len(report_files)} report(s)")

            # Load all reports
            all_reports = []
            for report_file in report_files:
                try:
                    with open(report_file, 'r') as f:
                        report = json.load(f)
                        report['filename'] = report_file.stem
                        all_reports.append(report)
                except Exception as e:
                    logger.error(f"Failed to load {report_file}: {e}")

            if all_reports:
                # Summary statistics
                st.markdown("### 📈 Overall Statistics")

                total_violations = sum(r['violations']['total_violations'] for r in all_reports)
                total_duration = sum(r['video_info']['duration_seconds'] for r in all_reports)
                avg_compliance = np.mean([r['compliance_summary']['compliant_percentage'] for r in all_reports])

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Videos", len(all_reports))

                with col2:
                    st.metric("Total Violations", total_violations)

                with col3:
                    st.metric("Total Duration", f"{total_duration:.1f}s")

                with col4:
                    st.metric("Avg Compliance", f"{avg_compliance:.1f}%")

                # Compliance trend
                st.markdown("---")
                st.markdown("### 📉 Compliance Trend")

                df_trend = pd.DataFrame([
                    {
                        'Video': r['video_info']['filename'],
                        'Compliance %': r['compliance_summary']['compliant_percentage'],
                        'Violations': r['violations']['total_violations']
                    }
                    for r in all_reports
                ])

                fig_trend = px.line(
                    df_trend,
                    x='Video',
                    y='Compliance %',
                    markers=True,
                    title='Compliance Rate by Video'
                )
                st.plotly_chart(fig_trend, use_container_width=True)

                # Violations by severity
                st.markdown("---")
                st.markdown("### ⚠️ Violations by Severity")

                severity_totals = {'LOW': 0, 'MEDIUM': 0, 'HIGH': 0, 'CRITICAL': 0}
                for r in all_reports:
                    for sev, count in r['violations']['violations_by_severity'].items():
                        severity_totals[sev] = severity_totals.get(sev, 0) + count

                fig_severity = px.bar(
                    x=list(severity_totals.keys()),
                    y=list(severity_totals.values()),
                    title='Total Violations by Severity',
                    labels={'x': 'Severity', 'y': 'Count'},
                    color=list(severity_totals.values()),
                    color_continuous_scale='reds'
                )
                st.plotly_chart(fig_severity, use_container_width=True)

                # Detailed report viewer
                st.markdown("---")
                st.markdown("### 📄 View Individual Reports")

                selected_report = st.selectbox(
                    "Select a report",
                    all_reports,
                    format_func=lambda x: f"{x['video_info']['filename']} - {x['violations']['total_violations']} violations"
                )

                if selected_report:
                    with st.expander("📋 Full Report", expanded=False):
                        st.json(selected_report)

# ============================================================================
# PAGE: ABOUT
# ============================================================================

elif page == "ℹ️ About":
    st.markdown('<p class="sub-header">ℹ️ About This System</p>',
                unsafe_allow_html=True)

    st.markdown("""
    ## Personal Protective Equipment Detection System
    
    ### 🎯 Purpose
    This AI-powered system automatically detects and verifies the presence of Personal 
    Protective Equipment (PPE) in images and videos to ensure workplace safety compliance.
    
    ### 🔧 Technical Specifications
    
    **Model Architecture:**
    - Base Model: YOLOv8 Nano
    - Framework: Ultralytics
    - Input Size: 640x640
    - Inference Speed: 30-50 FPS (CPU)
    
    **Detected Classes:**
    1. 🪖 Helmet / Hard Hat
    2. 🦺 Safety Vest
    3. 😷 Face Mask
    4. 🥽 Safety Goggles
    5. 🧤 Protective Gloves
    6. 👷 Person
    
    **Performance Metrics:**
    - mAP@0.5: **83.26%**
    - mAP@0.5-0.95: **44.50%**
    - Precision: **85.04%**
    - Recall: **80.85%**
    
    ### 📊 Training Details
    
    **Dataset:**
    - Total Images: 535
    - Training: 374 images
    - Validation: 54 images
    - Testing: 107 images
    
    **Training Parameters:**
    - Epochs: 100
    - Batch Size: 16
    - Image Size: 640x640
    - Optimizer: SGD
    - Training Time: ~5 minutes (T4 GPU)
    
    ### 🏭 Use Cases
    
    1. **Construction Sites:** Monitor hard hat and vest compliance
    2. **Manufacturing Plants:** Ensure protective gear usage
    3. **Warehouses:** Verify safety equipment in loading zones
    4. **Laboratory Settings:** Check for proper PPE in restricted areas
    5. **Quality Audits:** Automated compliance reporting
    
    ### ⚙️ Compliance Logic
    
    **Current Rules:**
    - Each detected person must have a helmet
    - Each detected person must have a safety vest
    - Additional PPE (mask, goggles, gloves) are tracked but not required
    
    **Customization:**
    The compliance logic can be customized based on:
    - Industry requirements
    - Site-specific regulations
    - Zone-based rules
    - Time-of-day policies
    
    ### 🚀 Deployment Options
    
    **Cloud Deployment:**
    - Streamlit Cloud (current)
    - Hugging Face Spaces
    - AWS EC2 / Azure VM
    - Google Cloud Run
    
    **Edge Deployment:**
    - NVIDIA Jetson Nano
    - Raspberry Pi 4
    - Intel Neural Compute Stick
    - Mobile devices (TFLite)
    
    **Enterprise Integration:**
    - REST API (FastAPI)
    - Docker containers
    - Kubernetes orchestration
    - RTSP camera integration
    
    ### 📈 Future Enhancements
    
    - [ ] Multi-camera surveillance system
    - [ ] Real-time alerts (SMS/Email)
    - [ ] Database integration (PostgreSQL)
    - [ ] Advanced analytics dashboard
    - [ ] Mobile application
    - [ ] Face recognition integration
    - [ ] Thermal imaging support
    - [ ] Action recognition (unsafe behaviors)
    
    ### 📚 Resources
    
    **Documentation:**
    - [Model Card](./MODEL_CARD.md)
    - [API Documentation](./API_DOCS.md)
    - [Deployment Guide](./DEPLOYMENT.md)
    
    **Source Code:**
    - GitHub: [Your Repository]
    - License: MIT
    
    ### 👨‍💻 Developer Information
    
    **Built by:** Your Name  
    **Contact:** your.email@example.com  
    **Version:** 1.0.0  
    **Last Updated:** {datetime.now().strftime('%B %Y')}
    
    ### 🙏 Acknowledgments
    
    - Ultralytics for YOLOv8
    - Streamlit for the web framework
    - Roboflow for dataset management
    - Open source community
    
    ### ⚖️ Legal Notice
    
    This system is designed to assist with safety compliance monitoring. It should not 
    replace human supervision and judgment. Always follow your organization's safety 
    protocols and local regulations.
    
    **Disclaimer:** The detection system may not be 100% accurate. Always verify critical 
    safety compliance manually.
    """)

    # System information
    st.markdown("---")
    st.markdown("### 💻 System Information")

    col1, col2 = st.columns(2)

    with col1:
        st.info(f"""
        **Model Path:**  
        `{detector.model_path}`
        
        **Classes:** {len(detector.classes)}  
        **Confidence Threshold:** {detector.conf_threshold}
        """)

    with col2:
        st.info(f"""
        **Streamlit Version:** {st.__version__}  
        **OpenCV Version:** {cv2.__version__}  
        **NumPy Version:** {np.__version__}
        """)

    # Credits
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 2rem; background-color: #f0f2f6; border-radius: 0.5rem;">
        <h3>🦺 Built with ❤️ for Workplace Safety</h3>
        <p>Thank you for using the PPE Detection System</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; padding: 1rem;">
    <p>PPE Detection System v1.0.0 | © 2024 | Made with Streamlit</p>
</div>
""", unsafe_allow_html=True)