
-- Synthetic University Data
-- Run after create_tables.sql

BEGIN;

-- 1. Insert courses
INSERT INTO courses (course_name, faculty, course_level)
VALUES
('Bachelor of Information Technology', 'IT', 'Bachelor'),
('Bachelor of Computer Science', 'IT', 'Bachelor'),
('Master of Data Science', 'IT', 'Master'),
('Master of Cyber Security', 'IT', 'Master'),
('Bachelor of Business', 'Business', 'Bachelor'),
('Master of Business Analytics', 'Business', 'Master'),
('Bachelor of Engineering', 'Engineering', 'Bachelor'),
('Master of Engineering', 'Engineering', 'Master'),
('Bachelor of Nursing', 'Health', 'Bachelor'),
('Bachelor of Psychology', 'Health', 'Bachelor');


-- 2. Generate 2,000 synthetic students
INSERT INTO students (
    first_name,
    age,
    student_type,
    admission_year
)
SELECT
    'Student_' || gs,
    18 + FLOOR(random() * 23)::INTEGER,
    CASE
        WHEN random() < 0.7 THEN 'Domestic'
        ELSE 'International'
    END,
    2022 + FLOOR(random() * 5)::INTEGER
FROM generate_series(1, 2000) AS gs;


-- 3. Generate enrolment records
-- Each student gets one enrolment for their admission year
-- and may receive a second enrolment in the following year

INSERT INTO enrolments (
    student_id,
    course_id,
    enrolment_year,
    status
)
SELECT
    s.student_id,
    c.course_id,
    s.admission_year,
    CASE
        WHEN random() < 0.10 THEN 'Withdrawn'
        WHEN random() < 0.20 THEN 'Completed'
        ELSE 'Enrolled'
    END
FROM students s
CROSS JOIN LATERAL (
    SELECT course_id
    FROM courses
    WHERE s.student_id IS NOT NULL
    ORDER BY random()
    LIMIT 1
) c;


-- 4. Add second-year enrolments for some students
INSERT INTO enrolments (
    student_id,
    course_id,
    enrolment_year,
    status
)
SELECT
    e.student_id,
    e.course_id,
    e.enrolment_year + 1,
    CASE
        WHEN random() < 0.15 THEN 'Withdrawn'
        ELSE 'Enrolled'
    END
FROM enrolments e
WHERE e.enrolment_year < 2026
  AND e.status = 'Enrolled'
  AND random() < 0.60;


-- 5. Generate academic results
-- Three fictional units per enrolment

INSERT INTO academic_results (
    enrolment_id,
    unit_code,
    grade,
    marks
)
SELECT
    e.enrolment_id,
    'UNIT' || LPAD(gs::TEXT, 3, '0'),
    CASE
        WHEN score.marks >= 80 THEN 'HD'
        WHEN score.marks >= 70 THEN 'D'
        WHEN score.marks >= 60 THEN 'C'
        WHEN score.marks >= 50 THEN 'P'
        ELSE 'F'
    END,
    score.marks
FROM enrolments e
CROSS JOIN generate_series(1, 3) AS gs
CROSS JOIN LATERAL (
    SELECT ROUND((random() * 100)::NUMERIC, 2) AS marks
    WHERE e.enrolment_id IS NOT NULL
      AND gs IS NOT NULL
) score;

COMMIT;
