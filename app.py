
import streamlit as st
import cv2
import numpy as np

from ai_scanner import scan_qr

# Page configuration
st.set_page_config(
    page_title="QR-Boost AI",
    page_icon="🔍",
    layout="wide"
)

# Title
st.title("QR-Boost AI")

st.subheader(
    "Intelligent QR Code Recognition Using "
    "Machine Learning and Adaptive Image Processing"
)

st.markdown("---")

# Sidebar
with st.sidebar:

    st.header("About the Project")

    st.write(
        "QR-Boost AI uses a trained Decision Tree "
        "to automatically select image enhancement "
        "techniques for degraded QR codes."
    )

    st.header("Technologies Used")

    st.markdown("""
    - Python
    - OpenCV
    - NumPy
    - Scikit-learn
    - Decision Tree Classifier
    - Streamlit
    """)

    st.header("Supported Conditions")

    st.markdown("""
    - Low brightness
    - Low contrast
    - Image blur
    - Image noise
    """)

# Image upload
uploaded_file = st.file_uploader(
    "Upload a QR Code Image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error("Invalid image file.")

    else:

        st.markdown("### Input Image")

        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            width=300
        )

        if st.button(
            "Scan QR Code",
            type="primary"
        ):

            with st.spinner("Analyzing QR image..."):

                data, method, confidence, processed, elapsed = (
                    scan_qr(image)
                )

            st.markdown("---")
            st.header("Scan Results")

            # Result metrics
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Selected Technique",
                method
            )

            col2.metric(
                "Model Confidence",
                f"{confidence * 100:.2f}%"
                if confidence is not None
                else "AI Not Required"
            )

            col3.metric(
                "Processing Time",
                f"{elapsed:.2f} ms"
            )

            # Decoding status
            if data:

                st.success(
                    "QR Code Successfully Decoded!"
                )

                st.subheader("Decoded Content")
                st.code(data, language=None)

            else:

                st.error(
                    "QR Code Could Not Be Decoded."
                )

            # Image comparison
            st.markdown("---")
            st.header("Image Comparison")

            left, right = st.columns(2)

            with left:

                st.subheader("Original Image")

                st.image(
                    cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    ),
                    width=350
                )

            with right:

                st.subheader("Processed Image")

                if processed.ndim == 3:

                    processed = cv2.cvtColor(
                        processed,
                        cv2.COLOR_BGR2RGB
                    )

                st.image(processed, width=350)

            if method == "Original":

                st.info(
                    "Original image decoded successfully. "
                    "AI enhancement was not required."
                )

            elif method == "Unrecoverable":

                st.warning(
                    "The AI predicted that the available "
                    "enhancement techniques may not "
                    "recover this image."
                )

            else:

                st.info(
                    f"The Decision Tree selected {method} "
                    "based on the extracted image features."
                )

st.markdown("---")

st.caption(
    "QR-Boost AI | Artificial Intelligence "
    "& Image Processing Mini Project"
)
