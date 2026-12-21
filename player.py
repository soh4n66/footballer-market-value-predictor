
import pyreadr
import pandas as pd

KEYS = ["Url", "Season_End_Year", "Squad", "Comp"]

# Load Standard table
standard = pyreadr.read_r(
    "data/big5_player_standard.rds"
)[None]

standard = standard[
    KEYS + ["Mins_Per_90_Playing"]
].rename(columns={
    "Mins_Per_90_Playing": "standard_90s"
})

tables = ["shooting", "passing", "possession", "defense", "misc"]

for name in tables:

    print("\n" + "=" * 65)
    print("COMPARING STANDARD WITH:", name.upper())

    df = pyreadr.read_r(
        f"data/big5_player_{name}.rds"
    )[None]

    df = df[KEYS + ["Mins_Per_90"]].rename(
        columns={"Mins_Per_90": "table_90s"}
    )

    merged = standard.merge(
        df,
        on=KEYS,
        how="inner",
        validate="one_to_one"
    )

    # Compare each table's minutes against Standard
    merged["coverage"] = (
        merged["table_90s"] / merged["standard_90s"]
    )

    # Avoid division by zero
    merged = merged[
        merged["standard_90s"] > 0
    ]

    for season, label in [
        (2025, "2024-25"),
        (2024, "2023-24"),
        (2023, "2022-23")
    ]:

        data = merged[
            merged["Season_End_Year"] == season
        ]

        if data.empty:
            continue

        print(f"\nSeason: {label}")
        print("Matched players:", len(data))
        print(
            "Median coverage:",
            round(data["coverage"].median() * 100, 1),
            "%"
        )
        print(
            "Mean coverage:",
            round(data["coverage"].mean() * 100, 1),
            "%"
        )
        print(
            "Players below 80% coverage:",
            round(
                (data["coverage"] < 0.8).mean() * 100,
                1
            ),
            "%"
        )

        if season == 2025:
            print("\n10 players with lowest coverage:")

            print(
                data.nsmallest(10, "coverage")[
                    KEYS + ["standard_90s", "table_90s", "coverage"]
                ].to_string(index=False)
            )