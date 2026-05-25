import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import os

# File Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

file_path = os.path.join(BASE_DIR, 'data', 'winequality-red.csv')

# Load Dataset
df = pd.read_csv(file_path)


def show_eda():

    # =========================
    # Dataset Shape
    # =========================
    st.subheader("Dataset Shape")

    rows, cols = df.shape

    st.write(f"Rows : {rows}")
    st.write(f"Columns : {cols}")

    # =========================
    # Dataset Columns
    # =========================
    st.subheader("Dataset Columns")

    st.write(list(df.columns))

    # =========================
    # Dataset Preview
    # =========================
    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # =========================
    # Statistical Summary
    # =========================
    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

    # =========================
    # Missing Values
    # =========================
    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().reset_index().rename(
            columns={
                'index': 'Columns',
                0: 'Missing Values'
            }
        )
    )

    # ==================================================
    # EDA STARTS HERE
    # ==================================================
    st.header("Exploratory Data Analysis")

    # =========================
    # Correlation Heatmap
    # =========================
    st.subheader("1. Correlation Heatmap")

    fig1, ax1 = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap='coolwarm',
        ax=ax1
    )

    st.pyplot(fig1)

    # =========================
    # Quality Distribution
    # =========================
    st.subheader("2. Wine Quality Distribution")

    fig2, ax2 = plt.subplots(figsize=(8, 5))

    sns.countplot(
        x='quality',
        data=df,
        ax=ax2
    )

    st.pyplot(fig2)

    # =========================
    # Alcohol vs Quality
    # =========================
    st.subheader("3. Alcohol vs Quality")

    fig3, ax3 = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        x='quality',
        y='alcohol',
        data=df,
        ax=ax3
    )

    st.pyplot(fig3)

    # =========================
    # Volatile Acidity vs Quality
    # =========================
    st.subheader("4. Volatile Acidity vs Quality")

    fig4, ax4 = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        x='quality',
        y='volatile acidity',
        data=df,
        ax=ax4
    )

    st.pyplot(fig4)

    # =========================
    # Density Distribution
    # =========================
    st.subheader("5. Density Distribution")

    fig5, ax5 = plt.subplots(figsize=(8, 5))

    sns.histplot(
        df['density'],
        kde=True,
        ax=ax5
    )

    st.pyplot(fig5)

    # =========================
    # Pairplot
    # =========================
    st.subheader("6. Pairplot")

    pairplot = sns.pairplot(
        df[
            [
                'alcohol',
                'volatile acidity',
                'citric acid',
                'quality'
            ]
        ]
    )

    st.pyplot(pairplot)