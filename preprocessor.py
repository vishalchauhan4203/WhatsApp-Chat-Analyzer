
import re
import pandas as pd


def preprocess(data):

    messages = []

    # WhatsApp message date and time pattern
    pattern = (
        r'^\[?'
        r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
        r',?\s+'
        r'(\d{1,2}:\d{2}(?::\d{2})?\s?(?:AM|PM|am|pm)?)'
        r'\]?\s*[-–]\s*'
        r'(.*)$'
    )

    current_message = None

    for line in data.splitlines():

        match = re.match(pattern, line)

        if match:

            if current_message is not None:
                messages.append(current_message)

            date = match.group(1)
            time = match.group(2)
            content = match.group(3)

            date_time = date + " " + time

            # Convert date and time
            parsed_date = pd.to_datetime(
                date_time,
                dayfirst=True,
                errors='coerce'
            )

            if pd.isna(parsed_date):
                current_message = None
                continue

            # Separate user and message
            if ': ' in content:

                user, message = content.split(': ', 1)

            else:

                user = "group_notification"
                message = content

            current_message = [
                parsed_date,
                user.strip(),
                message.strip()
            ]

        else:

            # Continue previous message
            if current_message is not None:
                current_message[2] += "\n" + line

    if current_message is not None:
        messages.append(current_message)

    # Create DataFrame
    df = pd.DataFrame(
        messages,
        columns=['date', 'user', 'message']
    )

    if df.empty:
        return df

    # Remove invalid dates
    df = df.dropna(subset=['date'])

    # Extract date information
    df['year'] = df['date'].dt.year
    df['month_num'] = df['date'].dt.month
    df['month'] = df['date'].dt.month_name()
    df['only_date'] = df['date'].dt.date
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour

    # Create time period
    df['period'] = df['date'].dt.strftime('%H') + '-' + (
        df['date'] + pd.Timedelta(hours=1)
    ).dt.strftime('%H')

    return df.reset_index(drop=True)
