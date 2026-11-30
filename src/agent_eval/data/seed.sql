-- Invented data for the evaluation tasks.
CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT NOT NULL, floor INTEGER NOT NULL);
CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT NOT NULL, department_id INTEGER NOT NULL REFERENCES departments(id),
  salary INTEGER NOT NULL, hired_year INTEGER NOT NULL);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, unit_price INTEGER NOT NULL, stock INTEGER NOT NULL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, product_id INTEGER NOT NULL REFERENCES products(id),
  quantity INTEGER NOT NULL, month TEXT NOT NULL, status TEXT NOT NULL);

INSERT INTO departments VALUES (1,'Engineering',3),(2,'Sales',1),(3,'Operations',2),(4,'People',1);
INSERT INTO employees VALUES
 (1,'Asha Verma',1,128000,2018),(2,'Ben Carter',1,112000,2021),(3,'Chen Wei',1,135000,2016),
 (4,'Dana Moss',2,88000,2022),(5,'Elif Kaya',2,97000,2019),(6,'Farid Haddad',2,91000,2020),
 (7,'Grace Lim',3,76000,2017),(8,'Hugo Brandt',3,72000,2023),(9,'Ines Duarte',3,81000,2015),
 (10,'Jonah Pratt',3,69000,2022),(11,'Kira Novak',4,84000,2019),(12,'Liam Osei',4,79000,2021);
INSERT INTO products VALUES
 (1,'Pallet scanner',420,35),(2,'Label printer',260,12),(3,'Safety vest',18,400),
 (4,'Dock sensor',150,0),(5,'Handheld radio',95,58);
INSERT INTO orders VALUES
 (1,1,4,'2024-01','shipped'),(2,2,2,'2024-01','shipped'),(3,3,60,'2024-01','cancelled'),
 (4,5,10,'2024-02','shipped'),(5,1,1,'2024-02','pending'),(6,3,120,'2024-02','shipped'),
 (7,4,8,'2024-03','pending'),(8,2,5,'2024-03','shipped'),(9,5,6,'2024-03','cancelled'),
 (10,3,45,'2024-03','shipped'),(11,1,3,'2024-03','shipped');
