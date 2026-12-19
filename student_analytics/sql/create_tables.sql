
-- Student Analytics Database Schema

-- 1. Students
CREATE TABLE IF NOT EXISTS students (
    student_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    first_name VARCHAR(100),
    age INTEGER,
    student_type VARCHAR(20),
    admission_year INTEGER
);

-- 2. Courses
CREATE TABLE IF NOT EXISTS courses (
    course_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    course_name VARCHAR(200),
    faculty VARCHAR(100),
    course_level VARCHAR(50)
);

-- 3. Enrolments
CREATE TABLE IF NOT EXISTS enrolments (
    enrolment_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    student_id INTEGER REFERENCES students(student_id),
    course_id INTEGER REFERENCES courses(course_id),
    enrolment_year INTEGER,
    status VARCHAR(30)
);

-- 4. Academic Results
CREATE TABLE IF NOT EXISTS academic_results (
    result_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    enrolment_id INTEGER REFERENCES enrolments(enrolment_id),
    unit_code VARCHAR(20),
    grade VARCHAR(10),
    marks NUMERIC(5,2)
);
