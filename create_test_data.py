import pandas as pd

employees = [
    {"Employee No": "T001", "Employee Name": "Alex Turner",     "Employee Mail": "alex.turner@company.com",    "Job Band": "JL5",  "Employee DU": "ONE_ADM",    "Project Type": "Bench",           "Bench Age": 20, "Non Prod Days": 0,  "Base City": "San Francisco", "Base Country": "USA", "Current City": "San Francisco(CA)", "Current Country": "USA", "Trip City": "Portland",        "Trip State": "Oregon",         "Primary Skill": "Technology|AWS|Kubernetes|Terraform|Docker",           "RPL": "Thomas Blank"},
    {"Employee No": "T002", "Employee Name": "Sophie Park",     "Employee Mail": "sophie.park@company.com",    "Job Band": "JL4",  "Employee DU": "TWO_ADM",    "Project Type": "Bench",           "Bench Age": 8,  "Non Prod Days": 0,  "Base City": "Austin",        "Base Country": "USA", "Current City": "Austin(TX)",        "Current Country": "USA", "Trip City": "Dallas",          "Trip State": "Texas",          "Primary Skill": "Technology|React|TypeScript|Next.js|GraphQL",          "RPL": "Andrew Johnson"},
    {"Employee No": "T003", "Employee Name": "Nathan Brooks",   "Employee Mail": "nathan.brooks@company.com",  "Job Band": "JL4",  "Employee DU": "THREE_ADM",  "Project Type": "Bench",           "Bench Age": 35, "Non Prod Days": 0,  "Base City": "Chicago",       "Base Country": "USA", "Current City": "Chicago(IL)",       "Current Country": "USA", "Trip City": "Milwaukee",       "Trip State": "Wisconsin",      "Primary Skill": "Technology|Python|Spark|Kafka|Airflow|SQL",            "RPL": "Thomas Blank"},
    {"Employee No": "T004", "Employee Name": "Diana White",     "Employee Mail": "diana.white@company.com",    "Job Band": "JL3B", "Employee DU": "ONE_ADM",    "Project Type": "Bench",           "Bench Age": 50, "Non Prod Days": 0,  "Base City": "New York",      "Base Country": "USA", "Current City": "New York(NY)",      "Current Country": "USA", "Trip City": "Newark",          "Trip State": "New Jersey",     "Primary Skill": "Technology|Java|Spring Boot|React|SQL|REST APIs",      "RPL": "Andrew Johnson"},
    {"Employee No": "T005", "Employee Name": "Ryan Choi",       "Employee Mail": "ryan.choi@company.com",      "Job Band": "JL5",  "Employee DU": "TWO_ADM",    "Project Type": "Bench",           "Bench Age": 15, "Non Prod Days": 0,  "Base City": "Seattle",       "Base Country": "USA", "Current City": "Seattle(WA)",       "Current Country": "USA", "Trip City": "Portland",        "Trip State": "Oregon",         "Primary Skill": "Technology|Python|Machine Learning|TensorFlow|PyTorch", "RPL": "Thomas Blank"},
    {"Employee No": "T006", "Employee Name": "Julia Martinez",  "Employee Mail": "julia.martinez@company.com", "Job Band": "JL4",  "Employee DU": "SAMPLE_ADM", "Project Type": "Bench",           "Bench Age": 42, "Non Prod Days": 0,  "Base City": "Denver",        "Base Country": "USA", "Current City": "Denver(CO)",        "Current Country": "USA", "Trip City": "Colorado Springs", "Trip State": "Colorado",       "Primary Skill": "Technology|.NET|Azure|Microservices|Docker|REST APIs", "RPL": "Andrew Johnson"},
    {"Employee No": "T007", "Employee Name": "Chris Evans",     "Employee Mail": "chris.evans@company.com",    "Job Band": "JL3A", "Employee DU": "THREE_ADM",  "Project Type": "Bench",           "Bench Age": 28, "Non Prod Days": 0,  "Base City": "Boston",        "Base Country": "USA", "Current City": "Boston(MA)",        "Current Country": "USA", "Trip City": "Providence",      "Trip State": "Rhode Island",   "Primary Skill": "Technology|Jira|Confluence|Agile|Tableau|Figma",       "RPL": "Thomas Blank"},
    {"Employee No": "T008", "Employee Name": "Grace Kim",       "Employee Mail": "grace.kim@company.com",      "Job Band": "JL5",  "Employee DU": "ONE_ADM",    "Project Type": "Bench",           "Bench Age": 60, "Non Prod Days": 0,  "Base City": "Washington",    "Base Country": "USA", "Current City": "Washington(DC)",    "Current Country": "USA", "Trip City": "Baltimore",       "Trip State": "Maryland",       "Primary Skill": "Technology|Java|Spring Security|OAuth|AWS|Kubernetes", "RPL": "Andrew Johnson"},
    {"Employee No": "T009", "Employee Name": "Liam Johnson",    "Employee Mail": "liam.johnson@company.com",   "Job Band": "JL4",  "Employee DU": "TWO_ADM",    "Project Type": "Bench",           "Bench Age": 18, "Non Prod Days": 0,  "Base City": "Atlanta",       "Base Country": "USA", "Current City": "Atlanta(GA)",       "Current Country": "USA", "Trip City": "Birmingham",      "Trip State": "Georgia",        "Primary Skill": "Technology|Jenkins|Ansible|Terraform|AWS|Linux",       "RPL": "Thomas Blank"},
    {"Employee No": "T010", "Employee Name": "Mia Robinson",    "Employee Mail": "mia.robinson@company.com",   "Job Band": "JL3B", "Employee DU": "THREE_ADM",  "Project Type": "Bench",           "Bench Age": 45, "Non Prod Days": 0,  "Base City": "Phoenix",       "Base Country": "USA", "Current City": "Phoenix(AZ)",       "Current Country": "USA", "Trip City": "Scottsdale",      "Trip State": "Arizona",        "Primary Skill": "Technology|.NET|C#|SQL|Azure|Angular",                 "RPL": "Andrew Johnson"},
    {"Employee No": "T011", "Employee Name": "Ethan Scott",     "Employee Mail": "ethan.scott@company.com",    "Job Band": "JL5",  "Employee DU": "ONE_ADM",    "Project Type": "Bench",           "Bench Age": 72, "Non Prod Days": 0,  "Base City": "Los Angeles",   "Base Country": "USA", "Current City": "Los Angeles(CA)",   "Current Country": "USA", "Trip City": "San Diego",       "Trip State": "California",     "Primary Skill": "Technology|Java|Microservices|Kafka|AWS|Spring Boot",  "RPL": "Thomas Blank"},
    {"Employee No": "T012", "Employee Name": "Olivia Harris",   "Employee Mail": "olivia.harris@company.com",  "Job Band": "JL4",  "Employee DU": "SAMPLE_ADM", "Project Type": "Bench",           "Bench Age": 30, "Non Prod Days": 0,  "Base City": "Houston",       "Base Country": "USA", "Current City": "Houston(TX)",       "Current Country": "USA", "Trip City": "Austin",          "Trip State": "Texas",          "Primary Skill": "Technology|Python|Machine Learning|R|Tableau|SQL",     "RPL": "Andrew Johnson"},
    {"Employee No": "T013", "Employee Name": "Noah Clark",      "Employee Mail": "noah.clark@company.com",     "Job Band": "JL3A", "Employee DU": "TWO_ADM",    "Project Type": "Bench",           "Bench Age": 5,  "Non Prod Days": 0,  "Base City": "Miami",         "Base Country": "USA", "Current City": "Miami(FL)",         "Current Country": "USA", "Trip City": "Fort Lauderdale", "Trip State": "Florida",        "Primary Skill": "Technology|React|JavaScript|HTML|CSS|Node.js",         "RPL": "Thomas Blank"},
    {"Employee No": "T014", "Employee Name": "Emma Lewis",      "Employee Mail": "emma.lewis@company.com",     "Job Band": "JL4",  "Employee DU": "THREE_ADM",  "Project Type": "Bench",           "Bench Age": 22, "Non Prod Days": 0,  "Base City": "Charlotte",     "Base Country": "USA", "Current City": "Charlotte(NC)",     "Current Country": "USA", "Trip City": "Raleigh",         "Trip State": "North Carolina", "Primary Skill": "Technology|Java|Spring Boot|Hibernate|SQL|REST APIs",  "RPL": "Andrew Johnson"},
    {"Employee No": "T015", "Employee Name": "William Hall",    "Employee Mail": "william.hall@company.com",   "Job Band": "JL5",  "Employee DU": "ONE_ADM",    "Project Type": "Bench",           "Bench Age": 55, "Non Prod Days": 0,  "Base City": "Dallas",        "Base Country": "USA", "Current City": "Dallas(TX)",        "Current Country": "USA", "Trip City": "Fort Worth",      "Trip State": "Texas",          "Primary Skill": "Technology|AWS|Azure|GCP|Terraform|Kubernetes|Docker", "RPL": "Thomas Blank"},
    {"Employee No": "T016", "Employee Name": "Isabella Young",  "Employee Mail": "isabella.young@company.com", "Job Band": "JL3B", "Employee DU": "SAMPLE_ADM", "Project Type": "Bench",           "Bench Age": 38, "Non Prod Days": 0,  "Base City": "Portland",      "Base Country": "USA", "Current City": "Portland(OR)",      "Current Country": "USA", "Trip City": "Salem",           "Trip State": "Oregon",         "Primary Skill": "Technology|Jira|Agile|Confluence|SQL|Power BI",        "RPL": "Andrew Johnson"},
    {"Employee No": "T017", "Employee Name": "James Allen",     "Employee Mail": "james.allen@company.com",    "Job Band": "JL4",  "Employee DU": "TWO_ADM",    "Project Type": "Production",      "Bench Age": 0,  "Non Prod Days": 0,  "Base City": "New York",      "Base Country": "USA", "Current City": "New York(NY)",      "Current Country": "USA", "Trip City": "Brooklyn",        "Trip State": "New York",       "Primary Skill": "Technology|Java|Kubernetes|Docker|Jenkins|SQL",        "RPL": "Thomas Blank"},
    {"Employee No": "T018", "Employee Name": "Charlotte King",  "Employee Mail": "charlotte.king@company.com", "Job Band": "JL5",  "Employee DU": "THREE_ADM",  "Project Type": "Production",      "Bench Age": 0,  "Non Prod Days": 0,  "Base City": "San Francisco", "Base Country": "USA", "Current City": "San Francisco(CA)", "Current Country": "USA", "Trip City": "Oakland",         "Trip State": "California",     "Primary Skill": "Technology|Python|Spark|Airflow|AWS|Redshift",         "RPL": "Andrew Johnson"},
    {"Employee No": "T019", "Employee Name": "Benjamin Wright", "Employee Mail": "benjamin.wright@company.com","Job Band": "JL3A", "Employee DU": "ONE_ADM",    "Project Type": "Training",        "Bench Age": 0,  "Non Prod Days": 10, "Base City": "Chicago",       "Base Country": "USA", "Current City": "Chicago(IL)",       "Current Country": "USA", "Trip City": "Naperville",      "Trip State": "Illinois",       "Primary Skill": "Technology|Java|Spring Boot|SQL|REST APIs",            "RPL": "Thomas Blank"},
    {"Employee No": "T020", "Employee Name": "Amelia Scott",    "Employee Mail": "amelia.scott@company.com",   "Job Band": "JL4",  "Employee DU": "SAMPLE_ADM", "Project Type": "Bench On-Notice", "Bench Age": 10, "Non Prod Days": 0,  "Base City": "Seattle",       "Base Country": "USA", "Current City": "Seattle(WA)",       "Current Country": "USA", "Trip City": "Bellevue",        "Trip State": "Washington",     "Primary Skill": "Technology|.NET|C#|Azure|SQL|Microservices",           "RPL": "Andrew Johnson"},
]

# 59 컬럼 순서 맞추기 (parseExcel.ts 기준)
col_order = [""] * 59
col_order[0]  = "Employee No"
col_order[1]  = "Employee Name"
col_order[2]  = "Employee Mail"
col_order[3]  = "Job Band"
col_order[7]  = "Employee DU"
col_order[13] = "Project Type"
col_order[27] = "Bench Age"
col_order[28] = "Non Prod Days"
col_order[29] = "Base City"
col_order[30] = "Base Country"
col_order[32] = "Current City"
col_order[33] = "Current Country"
col_order[34] = "Trip City"
col_order[35] = "Trip State"
col_order[38] = "Primary Skill"
col_order[58] = "RPL"

df = pd.DataFrame(employees)

# 빈 컬럼 채워서 59개 맞춤
for i, col in enumerate(col_order):
    if col and col not in df.columns:
        df[col] = ""

# 컬럼 순서 재배치
ordered_cols = [c if c else f"_col{i}" for i, c in enumerate(col_order)]
for col in ordered_cols:
    if col not in df.columns:
        df[col] = ""

df = df[ordered_cols]

output_path = r"c:\Users\yeonghwan\project\bench\semantic_search\test_employees.xlsx"
df.to_excel(output_path, index=False)
print(f"Saved: {output_path} ({len(employees)} employees)")
