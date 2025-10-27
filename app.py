import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Workplace Social Isolation Predictor",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        border: 2px solid #4CAF50;
        background-color: #f0f9ff;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Load the trained model and dataset
@st.cache_resource
def load_model():
    try:
        model = joblib.load('xgboost_classifier_tuned.joblib')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv('realistic_synthetic_workplace_isolation (1).csv')
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

# Feature encoding function
def encode_features(input_data):
    """Encode categorical features to match training data"""
    
    # Gender encoding: Female=0, Male=1, Other=2
    gender_map = {'Female': 0, 'Male': 1, 'Other': 2}
    
    # Marital status: Divorced=0, Married=1, Single=2, Widowed=3
    marital_map = {'Divorced': 0, 'Married': 1, 'Single': 2, 'Widowed': 3}
    
    # Education: Bachelor's=0, High School=1, Master's=2
    education_map = {"Bachelor's": 0, "High School": 1, "Master's": 2}
    
    # Work mode: Hybrid=0, On-site=1, Remote=2
    work_mode_map = {'Hybrid': 0, 'On-site': 1, 'Remote': 2}
    
    # Role level: Manager=0, Mid=1, Senior=2
    role_map = {'Manager': 0, 'Mid': 1, 'Senior': 2}
    
    input_data['gender'] = gender_map[input_data['gender']]
    input_data['marital_status'] = marital_map[input_data['marital_status']]
    input_data['education_level'] = education_map[input_data['education_level']]
    input_data['work_mode'] = work_mode_map[input_data['work_mode']]
    input_data['role_level'] = role_map[input_data['role_level']]
    input_data['promotion_last_3_years'] = 1 if input_data['promotion_last_3_years'] else 0
    
    return input_data

# Main app
def main():
    # Title and description
    st.title("🏢 Workplace Social Isolation Predictor")
    st.markdown("""
    This application uses a trained XGBoost classifier to predict social isolation levels in the workplace.
    Navigate through the tabs to explore the dataset, make predictions, and view model performance.
    """)
    
    # Load model and data
    model = load_model()
    df = load_dataset()
    
    if model is None or df is None:
        st.error("Failed to load model or dataset. Please check if files exist in the correct location.")
        return
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset Explorer", "🔮 Make Prediction", "📈 Model Performance", "💡 Data Insights"])
    
    # Tab 1: Dataset Explorer
    with tab1:
        st.header("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Features", len(df.columns) - 1)
        with col3:
            st.metric("Average Age", f"{df['age'].mean():.1f}")
        with col4:
            st.metric("Isolation Classes", df['social_isolation_rating'].nunique())
        
        st.subheader("Sample Data")
        
        # Add filters
        col1, col2, col3 = st.columns(3)
        with col1:
            work_mode_filter = st.multiselect(
                "Filter by Work Mode",
                options=df['work_mode'].unique(),
                default=df['work_mode'].unique()
            )
        with col2:
            gender_filter = st.multiselect(
                "Filter by Gender",
                options=df['gender'].unique(),
                default=df['gender'].unique()
            )
        with col3:
            isolation_filter = st.multiselect(
                "Filter by Isolation Rating",
                options=sorted(df['social_isolation_rating'].unique()),
                default=sorted(df['social_isolation_rating'].unique())
            )
        
        # Apply filters
        filtered_df = df[
            (df['work_mode'].isin(work_mode_filter)) &
            (df['gender'].isin(gender_filter)) &
            (df['social_isolation_rating'].isin(isolation_filter))
        ]
        
        st.dataframe(filtered_df, use_container_width=True, height=400)
        
        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv,
            file_name='filtered_workplace_data.csv',
            mime='text/csv',
        )
    
    # Tab 2: Make Prediction
    with tab2:
        st.header("Predict Social Isolation Level")
        st.markdown("Fill in the employee details below to get a prediction:")
        
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("👤 Demographics")
                age = st.slider("Age", 25, 65, 40)
                gender = st.selectbox("Gender", ["Male", "Female", "Other"])
                marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
                dependents = st.slider("Number of Dependents", 0, 5, 1)
                education_level = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's"])
            
            with col2:
                st.subheader("💼 Work Details")
                work_mode = st.selectbox("Work Mode", ["Remote", "Hybrid", "On-site"])
                avg_work_hours = st.slider("Average Work Hours/Week", 20, 70, 40)
                years_in_company = st.slider("Years in Company", 0, 30, 5)
                role_level = st.selectbox("Role Level", ["Mid", "Senior", "Manager"])
                commute_time_minutes = st.slider("Commute Time (minutes)", 0, 90, 30)
                annual_income_lpa = st.slider("Annual Income (LPA)", 3.0, 20.0, 10.0, 0.5)
            
            with col3:
                st.subheader("🧠 Well-being Metrics")
                stress_level = st.slider("Stress Level (1-10)", 1.0, 10.0, 5.0, 0.1)
                burnout_level = st.slider("Burnout Level (1-10)", 1.0, 10.0, 5.0, 0.1)
                anxiety_score = st.slider("Anxiety Score (1-10)", 1.0, 10.0, 5.0, 0.1)
                sleep_hours = st.slider("Average Sleep Hours", 4.0, 10.0, 7.0, 0.1)
            
            col4, col5 = st.columns(2)
            
            with col4:
                st.subheader("🤝 Support & Satisfaction")
                perceived_support_from_manager = st.slider("Manager Support (1-10)", 1.0, 10.0, 5.0, 0.1)
                work_life_balance_satisfaction = st.slider("Work-Life Balance (1-10)", 1.0, 10.0, 5.0, 0.1)
                job_satisfaction = st.slider("Job Satisfaction (1-10)", 1.0, 10.0, 5.0, 0.1)
                family_support_level = st.slider("Family Support (1-10)", 1.0, 10.0, 5.0, 0.1)
            
            with col5:
                st.subheader("📊 Performance")
                promotion_last_3_years = st.checkbox("Promoted in Last 3 Years")
                performance_rating = st.slider("Performance Rating (1-10)", 1.0, 10.0, 5.0, 0.1)
            
            submitted = st.form_submit_button("🔮 Predict Isolation Level", use_container_width=True)
            
            if submitted:
                # Prepare input data
                input_data = {
                    'age': age,
                    'gender': gender,
                    'marital_status': marital_status,
                    'dependents': dependents,
                    'education_level': education_level,
                    'work_mode': work_mode,
                    'avg_work_hours': avg_work_hours,
                    'years_in_company': years_in_company,
                    'role_level': role_level,
                    'commute_time_minutes': commute_time_minutes,
                    'annual_income_lpa': annual_income_lpa,
                    'stress_level': stress_level,
                    'burnout_level': burnout_level,
                    'anxiety_score': anxiety_score,
                    'perceived_support_from_manager': perceived_support_from_manager,
                    'work_life_balance_satisfaction': work_life_balance_satisfaction,
                    'job_satisfaction': job_satisfaction,
                    'family_support_level': family_support_level,
                    'sleep_hours': sleep_hours,
                    'promotion_last_3_years': promotion_last_3_years,
                    'performance_rating': performance_rating
                }
                
                # Encode features
                encoded_data = encode_features(input_data.copy())
                
                # Create DataFrame with correct column order
                feature_order = [
                    'age', 'gender', 'marital_status', 'dependents', 'education_level',
                    'work_mode', 'avg_work_hours', 'years_in_company', 'role_level',
                    'commute_time_minutes', 'annual_income_lpa', 'stress_level',
                    'burnout_level', 'anxiety_score', 'perceived_support_from_manager',
                    'work_life_balance_satisfaction', 'job_satisfaction', 'family_support_level',
                    'sleep_hours', 'promotion_last_3_years', 'performance_rating'
                ]
                
                input_df = pd.DataFrame([encoded_data])[feature_order]
                
                # Make prediction
                prediction = model.predict(input_df)[0]
                prediction_proba = model.predict_proba(input_df)[0]
                
                # Adjust prediction from 0-indexed to 1-indexed
                actual_rating = prediction + 1
                
                # Display prediction
                st.markdown("---")
                st.subheader("Prediction Results")
                
                # Color coding for isolation levels
                colors = {
                    1: "#2ecc71",  # Green
                    2: "#95e1d3",  # Light green
                    3: "#f39c12",  # Orange
                    4: "#e67e22",  # Dark orange
                    5: "#e74c3c"   # Red
                }
                
                labels = {
                    1: "No Isolation",
                    2: "Low Isolation",
                    3: "Moderate Isolation",
                    4: "High Isolation",
                    5: "Very High Isolation"
                }
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.markdown(f"""
                    <div style='padding: 30px; border-radius: 10px; background-color: {colors[actual_rating]}; text-align: center;'>
                        <h1 style='color: white; margin: 0;'>Level {actual_rating}</h1>
                        <h3 style='color: white; margin: 0;'>{labels[actual_rating]}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.write("**Confidence Levels:**")
                    for i, prob in enumerate(prediction_proba):
                        rating = i + 1
                        st.progress(float(prob), text=f"Level {rating} ({labels[rating]}): {prob*100:.1f}%")
                
                # Risk factors analysis
                st.subheader("📊 Risk Factor Analysis")
                
                risk_factors = []
                protective_factors = []
                
                if stress_level > 7:
                    risk_factors.append("⚠️ High stress level")
                if burnout_level > 7:
                    risk_factors.append("⚠️ High burnout level")
                if anxiety_score > 7:
                    risk_factors.append("⚠️ High anxiety score")
                if sleep_hours < 6:
                    risk_factors.append("⚠️ Insufficient sleep")
                if perceived_support_from_manager < 4:
                    risk_factors.append("⚠️ Low manager support")
                if work_life_balance_satisfaction < 4:
                    risk_factors.append("⚠️ Poor work-life balance")
                if job_satisfaction < 4:
                    risk_factors.append("⚠️ Low job satisfaction")
                if family_support_level < 4:
                    risk_factors.append("⚠️ Low family support")
                
                if perceived_support_from_manager >= 7:
                    protective_factors.append("✅ Strong manager support")
                if work_life_balance_satisfaction >= 7:
                    protective_factors.append("✅ Good work-life balance")
                if family_support_level >= 7:
                    protective_factors.append("✅ Strong family support")
                if sleep_hours >= 7:
                    protective_factors.append("✅ Adequate sleep")
                if promotion_last_3_years:
                    protective_factors.append("✅ Recent promotion")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Risk Factors:**")
                    if risk_factors:
                        for factor in risk_factors:
                            st.write(factor)
                    else:
                        st.write("✅ No major risk factors identified")
                
                with col2:
                    st.write("**Protective Factors:**")
                    if protective_factors:
                        for factor in protective_factors:
                            st.write(factor)
                    else:
                        st.write("⚠️ Few protective factors present")
    
    # Tab 3: Model Performance
    with tab3:
        st.header("Model Performance Metrics")
        
        # Prepare data for evaluation
        X = df.drop(columns=['social_isolation_rating'])
        y = df['social_isolation_rating'].astype(int) - 1  # Adjust to 0-indexed
        
        # Encode categorical features
        from sklearn.preprocessing import LabelEncoder
        
        X_encoded = X.copy()
        categorical_cols = ['gender', 'marital_status', 'education_level', 'work_mode', 'role_level']
        
        for col in categorical_cols:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col])
        
        # Convert boolean to int
        X_encoded['promotion_last_3_years'] = X_encoded['promotion_last_3_years'].astype(int)
        
        # Make predictions on full dataset
        y_pred = model.predict(X_encoded)
        
        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Overall Accuracy", f"{accuracy*100:.2f}%")
        with col2:
            st.metric("Total Predictions", len(y))
        with col3:
            st.metric("Classes", len(np.unique(y)))
        
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y, y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Level 1', 'Level 2', 'Level 3', 'Level 4', 'Level 5'],
                   yticklabels=['Level 1', 'Level 2', 'Level 3', 'Level 4', 'Level 5'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix - Social Isolation Prediction')
        st.pyplot(fig)
        
        # Classification Report
        st.subheader("Detailed Classification Report")
        report = classification_report(y, y_pred, target_names=['Level 1', 'Level 2', 'Level 3', 'Level 4', 'Level 5'], output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.background_gradient(cmap='RdYlGn', subset=['precision', 'recall', 'f1-score']), 
                    use_container_width=True)
        
        # Class distribution
        st.subheader("Class Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            pd.Series(y + 1).value_counts().sort_index().plot(kind='bar', ax=ax, color='steelblue')
            ax.set_xlabel('Isolation Level')
            ax.set_ylabel('Count')
            ax.set_title('Actual Distribution')
            ax.set_xticklabels(['Level 1', 'Level 2', 'Level 3', 'Level 4', 'Level 5'], rotation=0)
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 6))
            pd.Series(y_pred + 1).value_counts().sort_index().plot(kind='bar', ax=ax, color='coral')
            ax.set_xlabel('Isolation Level')
            ax.set_ylabel('Count')
            ax.set_title('Predicted Distribution')
            ax.set_xticklabels(['Level 1', 'Level 2', 'Level 3', 'Level 4', 'Level 5'], rotation=0)
            st.pyplot(fig)
    
    # Tab 4: Data Insights
    with tab4:
        st.header("Data Insights & Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Isolation by Work Mode")
            fig, ax = plt.subplots(figsize=(8, 6))
            df_grouped = df.groupby(['work_mode', 'social_isolation_rating']).size().unstack(fill_value=0)
            df_grouped.plot(kind='bar', stacked=True, ax=ax, colormap='RdYlGn_r')
            ax.set_xlabel('Work Mode')
            ax.set_ylabel('Count')
            ax.set_title('Social Isolation Distribution by Work Mode')
            ax.legend(title='Isolation Level', labels=['Level 1', 'Level 2', 'Level 3', 'Level 4', 'Level 5'])
            plt.xticks(rotation=0)
            st.pyplot(fig)
        
        with col2:
            st.subheader("Stress vs Burnout")
            fig, ax = plt.subplots(figsize=(8, 6))
            scatter = ax.scatter(df['stress_level'], df['burnout_level'], 
                               c=df['social_isolation_rating'], cmap='RdYlGn_r', alpha=0.6)
            ax.set_xlabel('Stress Level')
            ax.set_ylabel('Burnout Level')
            ax.set_title('Stress vs Burnout (colored by Isolation)')
            plt.colorbar(scatter, ax=ax, label='Isolation Level')
            st.pyplot(fig)
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Work-Life Balance Impact")
            fig, ax = plt.subplots(figsize=(8, 6))
            df.boxplot(column='work_life_balance_satisfaction', by='social_isolation_rating', ax=ax)
            ax.set_xlabel('Social Isolation Level')
            ax.set_ylabel('Work-Life Balance Satisfaction')
            ax.set_title('Work-Life Balance by Isolation Level')
            plt.suptitle('')
            st.pyplot(fig)
        
        with col4:
            st.subheader("Average Metrics by Isolation Level")
            metrics_df = df.groupby('social_isolation_rating')[['stress_level', 'burnout_level', 
                                                                 'anxiety_score', 'job_satisfaction']].mean()
            fig, ax = plt.subplots(figsize=(8, 6))
            metrics_df.plot(kind='bar', ax=ax)
            ax.set_xlabel('Isolation Level')
            ax.set_ylabel('Average Score')
            ax.set_title('Key Metrics by Isolation Level')
            ax.legend(loc='best')
            plt.xticks(rotation=0)
            st.pyplot(fig)
        
        # Correlation heatmap
        st.subheader("Feature Correlation Heatmap")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, ax=ax, 
                   square=True, linewidths=0.5)
        ax.set_title('Feature Correlation Heatmap')
        st.pyplot(fig)

if __name__ == "__main__":
    main()
