"""
Data & ML Copilot
A desktop application built with CustomTkinter that automates Data Cleaning, 
Exploratory Data Analysis (EDA), and Machine Learning Model Deployment.
It includes an AI Copilot powered by the Groq API (Llama 3).
"""

import io
import threading
import customtkinter as ctk
from tkinter import filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

# Scikit-learn imports for Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    VotingClassifier, VotingRegressor
)
from sklearn.metrics import accuracy_score, r2_score

# Open-Source import using the standard OpenAI client
from openai import OpenAI

# =====================================================================
# ⚠️ SECURITY WARNING: HARDCODED API KEY ⚠️
# If you upload this file to a PUBLIC GitHub repository, bots will 
# scrape this key. Only leave this hardcoded if the repo is PRIVATE.
# =====================================================================
client = OpenAI(
    api_key="PASTE_YOUR_ACTUAL_GROQ_API_KEY_HERE", 
    base_url="https://api.groq.com/openai/v1"
)

# --- UI Theme Setup ---
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

class DataCopilotApp(ctk.CTk):
    """Main application class for the Data & ML Copilot."""
    
    def __init__(self):
        super().__init__()
        self.title("Data & ML Copilot")
        self.geometry("1050x750")
        self.df = None # Holds the loaded Pandas DataFrame

        # --- Main Container Layout ---
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # --- Header & Theme Toggle ---
        self.header_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.header_frame.pack(fill="x", pady=(10, 10))

        self.header = ctk.CTkLabel(self.header_frame, text="Workspace", font=ctk.CTkFont(size=24, weight="bold"))
        self.header.pack(side="left")

        self.theme_switch = ctk.CTkSwitch(self.header_frame, text="Dark Mode", command=self.toggle_theme)
        self.theme_switch.pack(side="right")
        self.theme_switch.select() 
        ctk.set_appearance_mode("dark")

        # --- File Upload Section ---
        self.upload_btn = ctk.CTkButton(self.main_frame, text="Upload CSV Dataset", command=self.load_data)
        self.upload_btn.pack(pady=10)
        self.status_label = ctk.CTkLabel(self.main_frame, text="Status: Waiting for data...")
        self.status_label.pack(pady=5)

        # --- Target Variable Selection ---
        self.target_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.target_frame.pack(pady=10)
        self.target_label = ctk.CTkLabel(self.target_frame, text="Target Variable:")
        self.target_label.pack(side="left", padx=10)
        self.target_dropdown = ctk.CTkComboBox(self.target_frame, values=["Load data first..."], state="disabled")
        self.target_dropdown.pack(side="left", padx=10)

        # --- Action Buttons Layout ---
        self.action_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.action_frame.pack(pady=15, fill="x")

        self.clean_btn = ctk.CTkButton(self.action_frame, text="1. Auto-Clean", command=self.clean_data, state="disabled")
        self.clean_btn.pack(side="left", padx=5, expand=True)

        self.ai_btn = ctk.CTkButton(self.action_frame, text="2. AI Suggest", command=self.suggest_ml, state="disabled")
        self.ai_btn.pack(side="left", padx=5, expand=True)

        self.viz_btn = ctk.CTkButton(self.action_frame, text="3. Correlation", command=self.generate_correlation, state="disabled")
        self.viz_btn.pack(side="left", padx=5, expand=True)

        self.freq_btn = ctk.CTkButton(self.action_frame, text="4. Frequency Graph", command=self.plot_frequency, state="disabled")
        self.freq_btn.pack(side="left", padx=5, expand=True)

        self.train_btn = ctk.CTkButton(self.action_frame, text="5. Train & Compare", command=self.train_and_evaluate, state="disabled", fg_color="#2b7a4b", hover_color="#1e5c37")
        self.train_btn.pack(side="left", padx=5, expand=True)

        # --- Indeterminate Loading Animation ---
        self.loading_bar = ctk.CTkProgressBar(self.main_frame, mode="indeterminate", height=4)

        # --- Tabbed Interface Setup ---
        self.tabs = ctk.CTkTabview(self.main_frame)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=5)

        self.tab_overview = self.tabs.add("📋 Data Overview")
        self.tab_ai = self.tabs.add("🧠 AI Copilot")
        self.tab_viz = self.tabs.add("📊 Visualizations")
        self.tab_logs = self.tabs.add("⚙️ System Logs")

        # Tab: Data Overview (Monospaced font, no text wrapping for clean tables)
        self.overview_output = ctk.CTkTextbox(self.tab_overview, font=ctk.CTkFont(family="Consolas", size=13), wrap="none")
        self.overview_output.pack(fill="both", expand=True, padx=10, pady=10)
        self.overview_output.configure(state="disabled")

        # Tab: AI Output 
        self.ai_output = ctk.CTkTextbox(self.tab_ai, font=ctk.CTkFont(family="Segoe UI", size=15), wrap="word", fg_color="transparent")
        self.ai_output.pack(fill="both", expand=True, padx=10, pady=10)

        # Tab: Visualizations Dashboard
        self.viz_summary = ctk.CTkLabel(self.tab_viz, text="Run an analysis to generate insights...", font=ctk.CTkFont(size=14, weight="bold"))
        self.viz_summary.pack(pady=(10, 5))
        
        self.graph_frame = ctk.CTkFrame(self.tab_viz, fg_color="transparent")
        self.graph_frame.pack(fill="both", expand=True)

        self.leaderboard_box = ctk.CTkTextbox(self.tab_viz, height=80, font=ctk.CTkFont(family="Consolas", size=13), fg_color="#1e1e1e", text_color="#4ade80")
        self.leaderboard_box.pack(fill="x", padx=10, pady=(5, 10))
        self.leaderboard_box.insert("end", "Waiting for model training...\n")
        self.leaderboard_box.configure(state="disabled")

        # Tab: System Logs 
        self.output_textbox = ctk.CTkTextbox(self.tab_logs, font=ctk.CTkFont(family="Consolas", size=12))
        self.output_textbox.pack(fill="both", expand=True, padx=10, pady=10)

    # ==========================================
    # CORE APPLICATION FUNCTIONS
    # ==========================================

    def load_data(self):
        """Loads a CSV file into a Pandas DataFrame and enables the UI buttons."""
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if file_path:
            try:
                self.df = pd.read_csv(file_path)
                self.status_label.configure(text=f"Status: Loaded '{file_path.split('/')[-1]}' ({self.df.shape[0]} rows, {self.df.shape[1]} cols)")
                
                # Unlock the application tools now that data is present
                self.clean_btn.configure(state="normal")
                self.ai_btn.configure(state="normal")
                self.viz_btn.configure(state="normal")
                self.freq_btn.configure(state="normal") 
                self.train_btn.configure(state="normal")
                
                # Populate the Target Variable dropdown with column names
                columns = list(self.df.columns)
                self.target_dropdown.configure(state="normal", values=columns)
                self.target_dropdown.set(columns[-1]) # Default to the last column
                
                self.log_output(f"Data Loaded. Select your Target Variable from the dropdown.\n")
            except Exception as e:
                messagebox.showerror("Error", f"Could not read file: {e}")
                
    def clean_data(self):
        """Fills missing values and converts categories to basic numbers for overview purposes."""
        if self.df is not None:
            # Capture snapshot before cleaning
            buffer = io.StringIO()
            self.df.info(buf=buffer)
            raw_info = buffer.getvalue()
            raw_head = self.df.head(5).to_string()

            # Remove duplicate rows
            self.df = self.df.drop_duplicates()
            
            # Smart Imputation: Fill missing numbers with Median, text with Mode
            for col in self.df.columns:
                if self.df[col].dtype in ['float64', 'int64']:
                    self.df[col] = self.df[col].fillna(self.df[col].median())
                else:
                    self.df[col] = self.df[col].fillna(self.df[col].mode()[0])

            # Convert all text to numeric codes (Label Encoding) so the Correlation Matrix can read it
            le = LabelEncoder()
            for col in self.df.columns:
                if self.df[col].dtype == 'object':
                    self.df[col] = le.fit_transform(self.df[col].astype(str))

            self.log_output("Data Cleaned: Missing values filled and text converted to numbers.\n")

            # Capture snapshot after cleaning
            buffer = io.StringIO()
            self.df.info(buf=buffer)
            clean_info = buffer.getvalue()
            clean_head = self.df.head(5).to_string()

            # Format the Overview Tab
            display_text = "================= RAW DATA (BEFORE CLEANING) =================\n\n"
            display_text += f"{raw_info}\n\n"
            display_text += f"RAW DATA PREVIEW (5 ROWS):\n{raw_head}\n\n"
            display_text += "=" * 70 + "\n\n"
            display_text += "================= CLEAN DATA (AFTER CLEANING) ================\n\n"
            display_text += f"{clean_info}\n\n"
            display_text += f"CLEAN DATA PREVIEW (5 ROWS):\n{clean_head}\n"

            # Safely update the text box
            self.overview_output.configure(state="normal")
            self.overview_output.delete("1.0", "end")
            self.overview_output.insert("end", display_text)
            self.overview_output.configure(state="disabled")

            self.tabs.set("📋 Data Overview")

    def toggle_theme(self):
        """Switches the CustomTkinter UI between Dark and Light mode."""
        if self.theme_switch.get() == 1:
            ctk.set_appearance_mode("dark")
        else:
            ctk.set_appearance_mode("light")

    # ==========================================
    # VISUALIZATION FUNCTIONS
    # ==========================================

    def generate_correlation(self):
        """Generates a Spearman correlation heatmap to detect linear and non-linear relationships."""
        if self.df is None: return
        
        target_col = self.target_dropdown.get()
        if target_col not in self.df.columns:
            self.log_output("Please select a Target Variable from the dropdown first.\n")
            self.tabs.set("⚙️ System Logs")
            return

        self._clear_graph_frame()
        self.tabs.set("📊 Visualizations")
        
        numeric_df = self.df.select_dtypes(include='number')
        if numeric_df.empty:
            self.viz_summary.configure(text="No numeric data found. Please run Auto-Clean first.", text_color="red")
            return

        text_color = "black" if ctk.get_appearance_mode() == "Dark" else "black"
        fig, ax = plt.subplots(figsize=(8, 6))
        fig.patch.set_alpha(0.0) 
        ax.patch.set_alpha(0.0)

        # Use Spearman correlation to capture complex relationships, filling NaNs with 0 to prevent crashes
        corr_matrix = numeric_df.corr(method='spearman').fillna(0)
        
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", 
                    linewidths=1, linecolor='gray', ax=ax, 
                    cbar_kws={'shrink': .8, 'label': 'Correlation Strength (-1 to 1)'})

        # Explicitly label the axes
        ax.set_xlabel("Dataset Features", color=text_color, fontsize=12, labelpad=10, fontweight='bold')
        ax.set_ylabel("Dataset Features", color=text_color, fontsize=12, labelpad=10, fontweight='bold')
        ax.set_title("Feature Correlation Matrix", fontsize=16, pad=15, color=text_color, fontweight='bold')
        
        plt.xticks(rotation=45, ha='right', fontsize=10, color=text_color)
        plt.yticks(rotation=0, fontsize=10, color=text_color)
        
        # Colorize the heatmap legend to match the theme
        cbar = ax.collections[0].colorbar
        cbar.ax.yaxis.set_tick_params(color=text_color)
        cbar.ax.yaxis.label.set_color(text_color)
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=text_color)

        fig.tight_layout()
        self._embed_plot(fig)

        # --- Quick Baseline Accuracy Check ---
        try:
            if target_col in numeric_df.columns:
                X = numeric_df.drop(columns=[target_col]).fillna(0) 
                y = numeric_df[target_col].fillna(0)
                
                if X.empty:
                    self.viz_summary.configure(text="Not enough features to train a model.", text_color="red")
                    return

                # Scale data for better convergence
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)

                is_classification = len(y.unique()) < 20
                X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
                
                if is_classification:
                    # Soft Voting Combines the probability predictions of both algorithms
                    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
                    gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=42)
                    model = VotingClassifier(estimators=[('rf', rf), ('gb', gb)], voting='soft')
                    model.fit(X_train, y_train)
                    
                    acc = accuracy_score(y_test, model.predict(X_test))
                    metric_text = f"Ensemble Accuracy Rate: {acc*100:.1f}%"
                    
                    # Proxy model used solely to extract human-readable feature importances
                    proxy = RandomForestClassifier(n_estimators=50, random_state=42).fit(X, y)
                    importances = pd.Series(proxy.feature_importances_, index=X.columns)
                    
                else:
                    rf = RandomForestRegressor(n_estimators=100, random_state=42)
                    gb = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=42)
                    model = VotingRegressor(estimators=[('rf', rf), ('gb', gb)])
                    model.fit(X_train, y_train)
                    
                    acc = r2_score(y_test, model.predict(X_test))
                    metric_text = f"Ensemble R² Score: {acc:.3f}"
                    
                    proxy = RandomForestRegressor(n_estimators=50, random_state=42).fit(X, y)
                    importances = pd.Series(proxy.feature_importances_, index=X.columns)

                # Filter out noisy features (less than 1% impact)
                valid_features = importances[importances > 0.01].sort_values(ascending=False)
                top_features = valid_features.head(4).index.tolist()

                feature_str = ", ".join(top_features) if top_features else "None (Data is too noisy)"
                success_color = "#4ade80" if ctk.get_appearance_mode() == "Dark" else "#059669"
                
                self.viz_summary.configure(
                    text=f"🎯 Meta-Drivers: [{feature_str}]   |   ⚡ {metric_text}", 
                    text_color=success_color
                )
            else:
                self.viz_summary.configure(text="Target variable missing from correlation matrix.", text_color=text_color)
        except Exception as e:
            self.viz_summary.configure(text=f"Error calculating accuracy: {e}", text_color="red")
    
    def plot_frequency(self):
        """Draws a dual-pane dashboard showing the distribution curve and raw data points."""
        if self.df is None: return
        target_col = self.target_dropdown.get()
        if target_col not in self.df.columns: return

        self._clear_graph_frame()
        self.tabs.set("📊 Visualizations")
        self.viz_summary.configure(text=f"Data Analysis: {target_col}", text_color="white" if ctk.get_appearance_mode() == "Dark" else "black")

        text_color = "black" if ctk.get_appearance_mode() == "Dark" else "black"
        
        # Setup 2 subplots side-by-side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        fig.patch.set_alpha(0.0) 
        ax1.patch.set_alpha(0.0)
        ax2.patch.set_alpha(0.0)

        data = self.df[target_col].dropna()

        try:
            # Check if the data is numerical and has enough variance to draw a curve
            if pd.api.types.is_numeric_dtype(data) and len(data.unique()) > 10:
                sns.histplot(data, bins=20, kde=True, color="dodgerblue", ax=ax1)
                ax1.set_title(f"Distribution of '{target_col}'", color=text_color, pad=10, fontsize=12, fontweight='bold')
                ax1.set_xlabel(f"Value of {target_col}", color=text_color, fontweight='bold')
                ax1.set_ylabel("Record Count (Frequency)", color=text_color, fontweight='bold')
                
                sns.stripplot(x=data, color="lime", alpha=0.5, jitter=True, ax=ax2)
                ax2.set_title(f"Raw Data Spread: '{target_col}'", color=text_color, pad=10, fontsize=12, fontweight='bold')
                ax2.set_xlabel(f"Value of {target_col}", color=text_color, fontweight='bold')
                ax2.set_ylabel("Data Points Spread", color=text_color, fontweight='bold')
            else:
                # Fallback graph for simple categorical text data
                sns.countplot(y=data, palette="magma", ax=ax1)
                ax1.set_title(f"Category Counts for '{target_col}'", color=text_color, fontweight='bold')
                ax1.set_xlabel("Number of Occurrences", color=text_color, fontweight='bold')
                ax1.set_ylabel(f"Categories in {target_col}", color=text_color, fontweight='bold')
                ax2.axis('off') 
        except Exception as e:
            self.log_output(f"Graph error: {e}\n")

        for ax in [ax1, ax2]:
            ax.tick_params(colors=text_color)
            ax.xaxis.label.set_color(text_color)
            ax.yaxis.label.set_color(text_color)

        fig.tight_layout()
        self._embed_plot(fig)
        
        # Populate the statistics table
        self.leaderboard_box.configure(state="normal")
        self.leaderboard_box.delete("1.0", "end")
        self.leaderboard_box.insert("end", f"STATISTICS FOR '{target_col}':\nTotal Records: {len(data)} | Unique Values: {len(data.unique())}\n")
        self.leaderboard_box.configure(state="disabled")

    # ==========================================
    # AI & MACHINE LEARNING FUNCTIONS
    # ==========================================

    def suggest_ml(self):
        """Packages dataset metadata and sends it to Groq AI for an expert pipeline suggestion."""
        if self.df is not None:
            target = self.target_dropdown.get()
            self.log_output(f"\n--- AI Suggestions for predicting '{target}' ---\n")
            
            # Prepare metadata for the AI prompt
            buffer = io.StringIO()
            self.df.info(buf=buffer)
            df_info = buffer.getvalue()
            df_describe = self.df.describe().to_string()
            df_head = self.df.head(3).to_string()
            
            prompt = f"""
            Target Variable: '{target}'
            
            Dataset Schema:
            {df_info}
            
            Sample Data (first 3 rows):
            {df_head}
            
            Statistical Summary:
            {df_describe}
            
            Please provide a highly structured and easy-to-understand Machine Learning pipeline recommendation. Format your response clearly with plain-text headings and bullet points. Include:
            1. Problem Type: Is this a Classification or Regression problem?
            2. Preprocessing Steps: Specific instructions for encoding, scaling, or handling missing data based on the schema I provided.
            3. Top 3 Algorithms: Recommend 3 specific ML algorithms and briefly explain *why* they fit this exact dataset.
            4. Evaluation: What metrics should I use to evaluate success?
            """

            self.ai_btn.configure(state="disabled")
            self.loading_bar.pack(pady=(0, 10), fill="x", padx=20)
            self.loading_bar.start()

            # Thread the API call so the UI doesn't freeze while waiting for the network
            def fetch_and_display():
                response = self.call_llm(prompt)
                
                # THREAD SAFETY: Package all UI changes and send back to main thread
                def update_ui():
                    self.loading_bar.stop()
                    self.loading_bar.pack_forget()
                    
                    self.tabs.set("🧠 AI Copilot")
                    self.ai_output.delete("1.0", "end")
                    self.ai_output.insert("end", response)
                    
                    self.log_output("AI Suggestion generated successfully.\n")
                    self.ai_btn.configure(state="normal") 
                
                self.after(0, update_ui) # Safely update Tkinter
                
            threading.Thread(target=fetch_and_display, daemon=True).start()

    def train_and_evaluate(self):
        """
        The core AutoML engine. Scales data, deploys multiple algorithms including
        a Voting Ensemble, and generates a comparative visual dashboard.
        """
        if self.df is None: return
        
        target_col = self.target_dropdown.get()
        if target_col not in self.df.columns:
            self.log_output("Invalid target variable selected.\n")
            return

        self.log_output(f"--- Deploying Elite Ensemble Algorithms for '{target_col}' ---\n")
        self.train_btn.configure(state="disabled")
        self.loading_bar.pack(pady=(0, 10), fill="x", padx=20)
        self.loading_bar.start()

        # Isolate heavy ML math to a background thread
        def run_training():
            try:
                # 1. ONE-HOT ENCODING (The Ultimate Accuracy Booster)
                # Converts categories ('Red', 'Blue') into separate binary columns (1 or 0)
                # This prevents the AI from falsely thinking 'Blue' is mathematically greater than 'Red'
                X_raw = self.df.drop(columns=[target_col])
                X = pd.get_dummies(X_raw, drop_first=True) 
                
                y = self.df[target_col]
                
                # Determine task type (Classification vs Regression)
                if y.dtype == 'object':
                    le_y = LabelEncoder()
                    y = le_y.fit_transform(y.astype(str))
                    is_classification = True
                else:
                    is_classification = len(y.unique()) < 20

                # Standardize the variance for optimal gradient descent
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)

                X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

                results = {}
                
                # 2. Deploy Models & Record Accuracy Scores
                if is_classification:
                    rf = RandomForestClassifier(n_estimators=100, random_state=42)
                    gb = HistGradientBoostingClassifier(max_iter=150, random_state=42)
                    ensemble = VotingClassifier(estimators=[('Random Forest', rf), ('Gradient Boost', gb)], voting='soft')
                    
                    rf.fit(X_train, y_train)
                    gb.fit(X_train, y_train)
                    ensemble.fit(X_train, y_train)
                    
                    results['Random Forest'] = accuracy_score(y_test, rf.predict(X_test))
                    results['Gradient Boost'] = accuracy_score(y_test, gb.predict(X_test))
                    results['Meta-Ensemble'] = accuracy_score(y_test, ensemble.predict(X_test))
                    metric_name = "Accuracy"
                    
                    importances = pd.Series(rf.feature_importances_, index=X.columns)
                else:
                    rf = RandomForestRegressor(n_estimators=100, random_state=42)
                    gb = HistGradientBoostingRegressor(max_iter=150, random_state=42)
                    ensemble = VotingRegressor(estimators=[('Random Forest', rf), ('Gradient Boost', gb)])
                    
                    rf.fit(X_train, y_train)
                    gb.fit(X_train, y_train)
                    ensemble.fit(X_train, y_train)
                    
                    results['Random Forest'] = r2_score(y_test, rf.predict(X_test))
                    results['Gradient Boost'] = r2_score(y_test, gb.predict(X_test))
                    results['Meta-Ensemble'] = r2_score(y_test, ensemble.predict(X_test))
                    metric_name = "R² Score"
                    
                    importances = pd.Series(rf.feature_importances_, index=X.columns)

                # 3. Update UI with Data Vis & Leaderboards (Thread Safe)
                def update_ui_success():
                    self._clear_graph_frame()
                    text_color = "black" if ctk.get_appearance_mode() == "Dark" else "black"
                    
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
                    fig.patch.set_alpha(0.0) 
                    ax1.patch.set_alpha(0.0)
                    ax2.patch.set_alpha(0.0)
                    
                    # Chart 1: Model Comparison Bar Plot
                    sns.barplot(x=list(results.keys()), y=list(results.values()), palette="magma", ax=ax1)
                    ax1.set_title("Algorithm Performance Comparison", color=text_color, pad=10, fontweight='bold')
                    ax1.set_xlabel("Machine Learning Algorithms", color=text_color, fontweight='bold', labelpad=10)
                    ax1.set_ylabel(f"Final Score ({metric_name})", color=text_color, fontweight='bold')
                    ax1.tick_params(colors=text_color)
                    
                    for p in ax1.patches:
                        val = f"{p.get_height()*100:.1f}%" if is_classification else f"{p.get_height():.3f}"
                        ax1.annotate(val, (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom', color=text_color, fontweight='bold')
                    
                    # Chart 2: Top 5 Feature Importances
                    top_features = importances.sort_values(ascending=False).head(5)
                    sns.barplot(x=top_features.values, y=top_features.index, palette="viridis", ax=ax2)
                    ax2.set_title("Top 5 Driving Features", color=text_color, pad=10, fontweight='bold')
                    ax2.set_xlabel("Mathematical Impact Score", color=text_color, fontweight='bold')
                    ax2.set_ylabel("Dataset Columns", color=text_color, fontweight='bold')
                    ax2.tick_params(colors=text_color)

                    fig.tight_layout()
                    self._embed_plot(fig)
                    
                    # Build the text-based Leaderboard Table
                    table_text = f"| {'Algorithm Name':<20} | {'Score (' + metric_name + ')':<15} |\n"
                    table_text += "-" * 42 + "\n"
                    for algo, score in results.items():
                        formatted_score = f"{score*100:.2f}%" if is_classification else f"{score:.4f}"
                        table_text += f"| {algo:<20} | {formatted_score:<15} |\n"

                    self.leaderboard_box.configure(state="normal")
                    self.leaderboard_box.delete("1.0", "end")
                    self.leaderboard_box.insert("end", table_text)
                    self.leaderboard_box.configure(state="disabled")

                    self.viz_summary.configure(text=f"✅ Analysis Complete. Best Algorithm: Meta-Ensemble", text_color="#4ade80" if ctk.get_appearance_mode() == "Dark" else "#059669")
                    self.tabs.set("📊 Visualizations")

                self.after(0, update_ui_success)

            except Exception as e:
                def update_ui_fail():
                    self.log_output(f"Fatal error during deployment: {e}\n")
                    self.tabs.set("⚙️ System Logs")
                self.after(0, update_ui_fail)

            finally:
                def cleanup_ui():
                    self.loading_bar.stop()
                    self.loading_bar.pack_forget()
                    self.train_btn.configure(state="normal")
                self.after(0, cleanup_ui)

        threading.Thread(target=run_training, daemon=True).start()
        
    def call_llm(self, prompt):
        """Sends data to Groq with an optimized System Prompt for structured AI reasoning."""
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile", 
                messages=[
                    {
                        "role": "system", 
                        "content": "You are a Senior AI Architect mentoring a junior developer. Your goal is to provide clear, highly structured, and actionable machine learning advice. Use UPPERCASE headings, bullet points (-), and clean spacing to make your response highly readable in a simple text console. Do not use markdown bolding (**) as the UI does not support it."
                    },
                    {"role": "user", "content": prompt}
                ],
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"API Error: Make sure your Groq API key is valid. Details: {e}"
        
    # ==========================================
    # HELPER FUNCTIONS
    # ==========================================

    def _clear_graph_frame(self):
        """Wipes the visualization canvas clean."""
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

    def _embed_plot(self, fig):
        """Embeds a Matplotlib Figure into the CustomTkinter UI."""
        canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def log_output(self, text):
        """Appends text to the System Logs tab."""
        self.output_textbox.insert("end", text)
        self.output_textbox.see("end")

# Application Entry Point
if __name__ == "__main__":
    app = DataCopilotApp()
    app.mainloop()