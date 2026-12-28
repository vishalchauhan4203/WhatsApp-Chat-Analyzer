
import re
import pandas as pd
from collections import Counter
from wordcloud import WordCloud
from textblob import TextBlob


def fetch_stats(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    num_messages = df.shape[0]

    words = []
    for message in df['message']:
        words.extend(str(message).split())

    media_messages = df[
        df['message'].astype(str).str.contains(
            '<Media omitted>', case=False, na=False
        )
    ].shape[0]

    links = []
    for message in df['message']:
        found_links = re.findall(
            r'https?://\S+|www\.\S+', str(message)
        )
        links.extend(found_links)

    return num_messages, len(words), len(links), media_messages


def monthly_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df.groupby(
        ['year', 'month_num', 'month']
    ).count()['message'].reset_index().assign(
        time=lambda x: x['month'] + '-' + x['year'].astype(str)
    )


def daily_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df.groupby('only_date').count()['message'].reset_index()


def week_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['day_name'].value_counts()


def month_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['month'].value_counts()


def activity_heatmap(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df.pivot_table(
        index='day_name',
        columns='period',
        values='message',
        aggfunc='count',
        fill_value=0
    )


def create_wordcloud(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    text = ' '.join(
        df['message'].dropna().astype(str).tolist()
    )

    return WordCloud(
        width=800,
        height=400,
        background_color='white'
    ).generate(text if text.strip() else 'No Messages')


def most_common_words(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    stop_words = [
        'hai', 'the', 'ke', 'ka', 'ki', 'ko', 'me',
        'se', 'to', 'and', 'is', 'are', 'ho', 'na',
        'yes', 'no', 'ok', 'okay', 'you', 'i'
    ]

    words = []

    for message in df['message']:
        for word in str(message).lower().split():
            word = re.sub(r'[^\w]', '', word)

            if word and word not in stop_words:
                words.append(word)

    return pd.DataFrame(
        Counter(words).most_common(20)
    )


def emoji_helper(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002700-\U000027BF"
        "\U0001F900-\U0001F9FF"
        "]+"
    )

    emojis = []

    for message in df['message']:
        found = emoji_pattern.findall(str(message))
        emojis.extend(list(''.join(found)))

    return pd.DataFrame(
        Counter(emojis).most_common(),
        columns=['Emoji', 'Count']
    )


def most_busy_users(df):

    x = df['user'].value_counts().head(5)

    percent_df = (
        df['user'].value_counts(normalize=True) * 100
    ).round(2).reset_index()

    percent_df.columns = ['User', 'Percentage']

    return x, percent_df


# New Feature 1: Most Active Hours

def most_active_hours(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['hour'].value_counts().sort_index()


# New Feature 2: Sentiment Analysis

def sentiment_analysis(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    sentiments = []

    for message in df['message']:

        text = str(message)

        if text == '<Media omitted>' or not text.strip():
            continue

        polarity = TextBlob(text).sentiment.polarity

        if polarity > 0:
            sentiments.append('Positive')
        elif polarity < 0:
            sentiments.append('Negative')
        else:
            sentiments.append('Neutral')

    return pd.Series(sentiments).value_counts()


# New Feature 3: Most Active User

def active_user_analysis(df):

    return df['user'].value_counts().head(10)
