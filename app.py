
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import preprocessor
import helper


st.set_page_config(
    page_title="WhatsApp Chat Analyzer",
    page_icon="💬",
    layout="wide"
)

st.sidebar.title("WhatsApp Chat Analyzer")

uploaded_file = st.sidebar.file_uploader(
    "Upload WhatsApp Chat",
    type=["txt"]
)


if uploaded_file is not None:

    data = uploaded_file.getvalue().decode("utf-8", errors="replace")

    df = preprocessor.preprocess(data)

    if df.empty:
        st.error("No valid messages found. Please upload a valid WhatsApp TXT file.")
        st.stop()

    st.success("Chat uploaded successfully!")

    user_list = df['user'].unique().tolist()
    user_list.sort()
    user_list.insert(0, "Overall")

    selected_user = st.sidebar.selectbox(
        "Select User",
        user_list
    )

    if st.sidebar.button("Show Analysis"):

        st.title("WhatsApp Chat Analysis")

        # Top Statistics
        st.header("Top Statistics")

        num_messages, words, links, media_messages = helper.fetch_stats(
            selected_user, df
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Messages", num_messages)
        col2.metric("Total Words", words)
        col3.metric("Media Shared", media_messages)
        col4.metric("Links Shared", links)

        st.divider()

        # Monthly Timeline
        st.header("Monthly Timeline")

        timeline = helper.monthly_timeline(selected_user, df)

        if not timeline.empty:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(
                timeline['time'],
                timeline['message'],
                marker='o'
            )
            ax.set_xlabel("Month")
            ax.set_ylabel("Messages")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close(fig)

        # Daily Timeline
        st.header("Daily Timeline")

        daily = helper.daily_timeline(selected_user, df)

        if not daily.empty:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(
                daily['only_date'],
                daily['message']
            )
            ax.set_xlabel("Date")
            ax.set_ylabel("Messages")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close(fig)

        # Activity Map
        st.header("Activity Analysis")

        col1, col2 = st.columns(2)

        with col1:
            busy_day = helper.week_activity_map(
                selected_user, df
            )

            fig, ax = plt.subplots()
            ax.bar(busy_day.index, busy_day.values)
            ax.set_title("Most Busy Day")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            busy_month = helper.month_activity_map(
                selected_user, df
            )

            fig, ax = plt.subplots()
            ax.bar(busy_month.index, busy_month.values)
            ax.set_title("Most Busy Month")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close(fig)

        # Activity Heatmap
        st.header("Weekly Activity Heatmap")

        heatmap = helper.activity_heatmap(
            selected_user, df
        )

        if not heatmap.empty:
            fig, ax = plt.subplots(figsize=(12, 5))
            sns.heatmap(
                heatmap,
                ax=ax,
                cmap="viridis"
            )
            st.pyplot(fig)
            plt.close(fig)

        # Word Cloud
        st.header("Word Cloud")

        wordcloud = helper.create_wordcloud(
            selected_user, df
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud)
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

        # Most Common Words
        st.header("Most Common Words")

        common_words = helper.most_common_words(
            selected_user, df
        )

        if not common_words.empty:
            fig, ax = plt.subplots()
            ax.barh(
                common_words[0],
                common_words[1]
            )
            ax.invert_yaxis()
            ax.set_xlabel("Frequency")
            st.pyplot(fig)
            plt.close(fig)

        # Emoji Analysis
        st.header("Emoji Analysis")

        emoji_df = helper.emoji_helper(
            selected_user, df
        )

        if not emoji_df.empty:
            st.dataframe(
                emoji_df,
                use_container_width=True
            )
        else:
            st.info("No emojis found.")

        # Most Active Users
        if selected_user == "Overall":

            st.header("Most Active Users")

            active_users, percent_df = helper.most_busy_users(df)

            fig, ax = plt.subplots()
            ax.bar(
                active_users.index,
                active_users.values
            )
            ax.set_ylabel("Messages")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("User Message Percentage")

            st.dataframe(
                percent_df,
                use_container_width=True
            )

            # Top 10 Active Users
            st.header("Top 10 Active Users")

            top_users = helper.active_user_analysis(df)

            fig, ax = plt.subplots()
            ax.barh(
                top_users.index,
                top_users.values
            )
            ax.invert_yaxis()
            ax.set_xlabel("Messages")
            st.pyplot(fig)
            plt.close(fig)

        # Most Active Hours
        st.header("Most Active Hours")

        active_hours = helper.most_active_hours(
            selected_user, df
        )

        if not active_hours.empty:

            fig, ax = plt.subplots(figsize=(10, 4))

            ax.bar(
                active_hours.index,
                active_hours.values
            )

            ax.set_xlabel("Hour of Day")
            ax.set_ylabel("Number of Messages")
            ax.set_xticks(range(24))

            st.pyplot(fig)
            plt.close(fig)

        # Sentiment Analysis
        st.header("Sentiment Analysis")

        sentiment = helper.sentiment_analysis(
            selected_user, df
        )

        if not sentiment.empty:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Positive Messages",
                sentiment.get("Positive", 0)
            )

            col2.metric(
                "Negative Messages",
                sentiment.get("Negative", 0)
            )

            col3.metric(
                "Neutral Messages",
                sentiment.get("Neutral", 0)
            )

            fig, ax = plt.subplots()

            ax.pie(
                sentiment.values,
                labels=sentiment.index,
                autopct='%1.1f%%',
                startangle=90
            )

            st.pyplot(fig)
            plt.close(fig)

        st.success("Chat analysis completed successfully!")

