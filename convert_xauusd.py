import csv

def convert_ohlc_file(input_filename, output_filename):
    """
    Reads a tab-separated OHLC file with columns:
        Time, Open, High, Low, Close, (extra), Volume
    and writes a comma-separated file with:
        timestamp, open, high, low, close, volume

    The timestamp is changed from YYYY-MM-DD HH:MM:SS to YYYY.MM.DD HH:MM:SS.
    Volume is formatted with 5 decimal places.
    """
    with open(input_filename, 'r', newline='', encoding='utf-8') as infile, \
         open(output_filename, 'w', newline='', encoding='utf-8') as outfile:

        reader = csv.reader(infile, delimiter='\t')
        writer = csv.writer(outfile, quoting=csv.QUOTE_MINIMAL)

        # Write new header
        writer.writerow(['timestamp', 'open', 'high', 'low', 'close', 'volume'])

        # Skip the original header line (first row)
        next(reader, None)

        for row in reader:
            if not row:
                continue
            # Expect at least 6 columns; the last column is volume
            if len(row) < 6:
                print(f"Skipping malformed row: {row}")
                continue

            # Extract fields
            timestamp = row[0]                # e.g., "2021-12-06 17:00:00"
            open_val = float(row[1])
            high_val = float(row[2])
            low_val = float(row[3])
            close_val = float(row[4])
            volume_val = float(row[-1])       # last column is volume

            # Reformat timestamp: replace '-' with '.' in the date part
            date_part, time_part = timestamp.split(' ')
            new_date = date_part.replace('-', '.')
            new_timestamp = f"{new_date} {time_part}"

            # Write row with desired formatting
            writer.writerow([
                new_timestamp,
                f"{open_val:.3f}",
                f"{high_val:.3f}",
                f"{low_val:.3f}",
                f"{close_val:.3f}",
                f"{volume_val:.5f}"
            ])

if __name__ == "__main__":
    input_file = "XAUUSD_M15.csv"
    output_file = "XAUUSD_M15_converted.csv"
    convert_ohlc_file(input_file, output_file)
    print(f"Conversion complete. Output saved to {output_file}")