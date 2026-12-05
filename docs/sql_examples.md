# SQL examples on the games table

These queries run on the `games` table made by `games_db.py` (one row per cleaned game, no names). `sql_report.py` builds the table in memory from a PGN file. In each query, `score` is 1 for a win, 0.5 for a draw and 0 for a loss, and `expected` is the expected score from the rating gap.

## 1. Score by opening family

The average score and expected score for each opening family with at least 40 games, best first.

```sql
SELECT opening_family,
       COUNT(*)                         AS games,
       ROUND(AVG(score), 3)             AS score,
       ROUND(AVG(expected), 3)          AS expected,
       ROUND(AVG(score - expected), 3)  AS difference
FROM games
WHERE opening_family IS NOT NULL
GROUP BY opening_family
HAVING COUNT(*) >= 40
ORDER BY difference DESC;
```

## 2. Best and worst month

The month with the highest and the month with the lowest average score, among months with at least 20 games.

```sql
WITH monthly AS (
    SELECT strftime('%Y-%m', played_on) AS month,
           COUNT(*)                     AS games,
           AVG(score)                   AS score
    FROM games
    GROUP BY month
    HAVING COUNT(*) >= 20
)
SELECT 'best' AS which, month, games, ROUND(score, 3) AS score
FROM (SELECT * FROM monthly ORDER BY score DESC, month LIMIT 1)
UNION ALL
SELECT 'worst', month, games, ROUND(score, 3)
FROM (SELECT * FROM monthly ORDER BY score ASC, month LIMIT 1);
```

## 3. Score by rating-gap bucket

The average score in buckets of the rating gap (my rating minus my opponent's), with CASE WHEN making the buckets.

```sql
SELECT CASE
           WHEN rating_diff < -100 THEN '1: more than 100 below'
           WHEN rating_diff < -25  THEN '2: 26 to 100 below'
           WHEN rating_diff <= 25  THEN '3: within 25'
           WHEN rating_diff <= 100 THEN '4: 26 to 100 above'
           ELSE                         '5: more than 100 above'
       END                     AS gap_bucket,
       COUNT(*)                AS games,
       ROUND(AVG(score), 3)    AS score,
       ROUND(AVG(expected), 3) AS expected
FROM games
GROUP BY gap_bucket
ORDER BY gap_bucket;
```

## 4. Win rate by colour and time group

The share of games won, drawn and lost for each colour and time control group.

```sql
SELECT colour,
       time_group,
       COUNT(*)                                                AS games,
       ROUND(AVG(CASE WHEN result = 'win'  THEN 1.0 ELSE 0 END), 3) AS win_rate,
       ROUND(AVG(CASE WHEN result = 'draw' THEN 1.0 ELSE 0 END), 3) AS draw_rate,
       ROUND(AVG(CASE WHEN result = 'loss' THEN 1.0 ELSE 0 END), 3) AS loss_rate
FROM games
GROUP BY colour, time_group
ORDER BY colour, time_group;
```

## 5. Average score over the last 20 games

A rolling average of the score over each game and the 19 games before it, using a window function.

```sql
SELECT game_no,
       played_on,
       score,
       ROUND(AVG(score) OVER (ORDER BY played_on, game_no ROWS 19 PRECEDING), 3) AS last_20_score
FROM games
ORDER BY played_on, game_no;
```
