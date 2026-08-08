SELECT subreddit, MIN(created_date) AS earliest, COUNT(*) AS total
FROM posts
GROUP BY subreddit
ORDER BY earliest;

SELECT COUNT(*) FROM scan_log WHERE month LIKE 'cc/post/%';

SELECT post_id, subreddit, title, selftext, score, num_comments, created_date
FROM posts
ORDER BY RANDOM()
LIMIT 10;

SELECT title, selftext
FROM posts
WHERE post_id = '1p52wd6'; # k670yl 1cbuf6i 1gecu5l 1791pqo 1p52wd6

ALTER TABLE posts
  ADD COLUMN label_depression   BOOLEAN,
  ADD COLUMN label_anxiety      BOOLEAN,
  ADD COLUMN label_ocd          BOOLEAN,
  ADD COLUMN label_side_effects BOOLEAN;

--------- Check empty posts
SELECT COUNT(*) FROM posts
WHERE selftext IS NULL 
   OR selftext = ''
   OR selftext = '[removed]'
   OR selftext = '[deleted]';

SELECT 
  subreddit,
  COUNT(*) AS empty_posts
FROM posts
WHERE selftext IS NULL 
   OR selftext = ''
   OR selftext = '[removed]'
   OR selftext = '[deleted]'
GROUP BY subreddit
ORDER BY empty_posts DESC;

DELETE FROM posts
WHERE selftext IS NULL 
   OR selftext = ''
   OR selftext = '[removed]'
   OR selftext = '[deleted]';

---- clean up orphaned comments
DELETE FROM comments
WHERE post_id NOT IN (SELECT post_id FROM posts);

---- depression related columns
ALTER TABLE posts
  ADD COLUMN depression_outcome   TEXT,
  ADD COLUMN comorbid_conditions  TEXT[];

---- check labelled posts counts
SELECT 
  COUNT(*) FILTER (WHERE label_depression IS NOT NULL) AS labelled,
  COUNT(*) FILTER (WHERE label_depression IS NULL)     AS remaining,
  COUNT(*) FILTER (WHERE label_depression = TRUE)      AS depression,
  COUNT(*) FILTER (WHERE label_anxiety = TRUE)         AS anxiety,
  COUNT(*) FILTER (WHERE label_ocd = TRUE)             AS ocd,
  COUNT(*) FILTER (WHERE label_side_effects = TRUE)    AS side_effects
FROM posts;

---- Check depression posts
SELECT COUNT(*) FROM posts WHERE label_depression = TRUE;

SELECT title, selftext
FROM posts
WHERE label_depression = TRUE
  AND selftext IS NOT NULL
  AND selftext NOT IN ('', '[removed]', '[deleted]')
LIMIT 1;

---- Clear posts labels
UPDATE posts
SET label_depression   = NULL,
    label_anxiety      = NULL,
    label_ocd          = NULL,
    label_side_effects = NULL,
    depression_outcome  = NULL,
    comorbid_conditions = NULL;

-- How many depression posts total, and how many have been sublabelled
SELECT
  COUNT(*) FILTER (WHERE label_depression = TRUE)                          AS depression_posts_total,
  COUNT(*) FILTER (WHERE label_depression = TRUE AND depression_outcome IS NOT NULL) AS sublabelled,
  COUNT(*) FILTER (WHERE label_depression = TRUE AND depression_outcome IS NULL
                     AND selftext NOT IN ('', '[removed]', '[deleted]')
                     AND selftext IS NOT NULL)                             AS remaining
FROM posts;

SELECT
  COUNT(*)                                             AS total_posts,
  COUNT(*) FILTER (WHERE label_depression IS NOT NULL) AS labelled,
  COUNT(*) FILTER (WHERE label_depression IS NULL)     AS unlabelled
FROM posts;

-------------------------
SELECT depression_outcome, COUNT(*) AS count
FROM posts
WHERE label_depression = TRUE
GROUP BY depression_outcome
ORDER BY count DESC;

---------- Select longer positive stories -----------
SELECT post_id, subreddit, title, selftext,
       LENGTH(selftext) AS text_length
FROM posts
WHERE label_depression = TRUE
  AND depression_outcome = 'positive'
  AND selftext IS NOT NULL
  AND selftext NOT IN ('', '[removed]', '[deleted]')
  AND LENGTH(selftext) > (
    SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY LENGTH(selftext))
    FROM posts
    WHERE label_depression = TRUE
      AND depression_outcome = 'positive'
      AND selftext IS NOT NULL
      AND selftext NOT IN ('', '[removed]', '[deleted]')
  )
ORDER BY text_length DESC
LIMIT 20;