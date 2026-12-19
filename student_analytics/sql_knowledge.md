# InsightForge — Student Analytics SQL Knowledge Base

## 1. Database Overview

**Database:** PostgreSQL  
**Domain:** Synthetic Australian University Student Analytics

This database contains synthetic student, course, enrolment and academic performance information.

The Student Analytics Agent uses this knowledge to generate accurate, read-only PostgreSQL queries.

**Important:** All column names, join keys and status values in this sample must be verified against the actual database schema before indexing.

## 2. Table Descriptions

### students

Contains student-level demographic and classification information.

| Column | Description |
|---|---|
| student_id | Unique student identifier |
| student_type | Domestic or International student |
| gender | Student gender |
| date_of_birth | Student date of birth |

**Business rules:**
- Use `COUNT(DISTINCT student_id)` when calculating unique student headcount.
- Do not confuse student headcount with enrolment count.
- A student may have multiple enrolments.

### courses

Contains university course information.

| Column | Description |
|---|---|
| course_id | Unique course identifier |
| course_name | Course name |
| course_level | Bachelor, Master or other qualification level |
| faculty | Faculty offering the course |

### enrolments

Contains student enrolment records.

| Column | Description |
|---|---|
| enrolment_id | Unique enrolment record |
| student_id | Student associated with the enrolment |
| course_id | Course associated with the enrolment |
| enrolment_year | Academic year of enrolment |
| status | Enrolment status |

**Business rules:**
- One student may have multiple enrolment records.
- Withdrawal rate is calculated using enrolment records, not distinct students.
- Filter by `enrolment_year` when the question specifies an academic year.

### academic_results

Contains academic outcomes associated with students and their studies.

Possible attributes include result identifiers, student identifiers, enrolment identifiers, grades and marks.

**Important:** Verify the actual columns and relationship keys before writing SQL involving academic results.

## 3. Table Relationships

Expected relationships:

- `students.student_id = enrolments.student_id`
- `courses.course_id = enrolments.course_id`

For academic results, use the actual foreign key defined in the database.

Do not invent joins based only on similarly named columns.

## 4. Business Definitions

### Student Headcount

The number of unique students meeting the specified conditions.

**Formula:**

`COUNT(DISTINCT student_id)`

Use this for questions such as:

- How many domestic students are enrolled?
- How many international students studied in 2025?

### Total Enrolments

The number of enrolment records meeting the specified conditions.

**Formula:**

`COUNT(*)`

Use this for questions such as:

- How many course enrolments occurred in 2025?
- Which courses had the highest enrolment volumes?

### Withdrawal Rate

Percentage of enrolment records with a withdrawn status.

**Formula:**

`Withdrawal Rate = (Withdrawn Enrolments / Total Enrolments) × 100`

**Rules:**
- Apply the same year and course filters to the numerator and denominator.
- Confirm the actual stored withdrawal status value.
- Do not count distinct students unless the user specifically requests a student-based withdrawal rate.
- Use `NULLIF` to avoid division by zero.

### Failure Rate

Percentage of relevant academic result records classified as failures.

**Formula:**

`Failure Rate = (Failed Results / Total Eligible Results) × 100`

**Rules:**
- Verify which grades represent failure.
- Confirm whether withdrawn, incomplete or ungraded results should be excluded.
- Use the appropriate result-level denominator.
- Do not assume that a failed unit means the entire course was failed.

## 5. Approved SQL Examples

### Example 1 — Student Count by Student Type

**Question:** How many domestic and international students are in the database?

```sql
SELECT
    student_type,
    COUNT(DISTINCT student_id) AS total_students
FROM students
GROUP BY student_type
ORDER BY total_students DESC;
```

### Example 2 — Course Enrolments by Year

**Question:** Which courses had the most enrolments in 2025?

```sql
SELECT
    c.course_name,
    COUNT(*) AS total_enrolments
FROM enrolments e
JOIN courses c
    ON e.course_id = c.course_id
WHERE e.enrolment_year = 2025
GROUP BY c.course_id, c.course_name
ORDER BY total_enrolments DESC;
```

### Example 3 — Withdrawal Rate by Course

**Question:** Which courses had the highest withdrawal rates in 2025?

```sql
SELECT
    c.course_id,
    c.course_name,
    COUNT(*) AS total_enrolments,
    COUNT(*) FILTER (
        WHERE LOWER(e.status) = 'withdrawn'
    ) AS withdrawn_enrolments,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE LOWER(e.status) = 'withdrawn'
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS withdrawal_rate
FROM enrolments e
JOIN courses c
    ON e.course_id = c.course_id
WHERE e.enrolment_year = 2025
GROUP BY c.course_id, c.course_name
ORDER BY withdrawal_rate DESC;
```

### Example 4 — Domestic and International Enrolments

**Question:** How many domestic and international enrolments occurred in 2025?

```sql
SELECT
    s.student_type,
    COUNT(*) AS total_enrolments
FROM enrolments e
JOIN students s
    ON e.student_id = s.student_id
WHERE e.enrolment_year = 2025
GROUP BY s.student_type
ORDER BY total_enrolments DESC;
```

## 6. SQL Generation Guidelines

The Student Analytics Agent must:

1. Retrieve relevant SQL knowledge before generating queries.
2. Inspect the live database schema to confirm column names.
3. Generate PostgreSQL-compatible, read-only `SELECT` statements.
4. Use explicit JOIN conditions.
5. Apply requested year, course and student-type filters.
6. Use `COUNT(DISTINCT ...)` for unique student headcount.
7. Use `NULLIF` when calculating ratios.
8. Avoid `SELECT *` unless necessary.
9. Never invent data or missing business definitions.
10. Explain the query results using the actual returned values.

## 7. Context Engineering Metadata

When indexing this document into Qdrant, preserve metadata such as:

- `domain`: student_analytics
- `source`: sql_knowledge.md
- `knowledge_type`: schema / relationship / business_rule / sql_example
- `database`: postgresql
- `verified`: false (until checked against the database)

Retrieve only the relevant sections for each question rather than supplying the entire knowledge base to the LLM.