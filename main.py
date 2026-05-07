from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import numpy as np
import json

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model = SentenceTransformer("all-MiniLM-L6-v2")

# In-memory profile cache: list of {id, name, title, vector}
profile_cache: list[dict] = []

class EmbedRequest(BaseModel):
    text: str

@app.post("/embed")
def embed(req: EmbedRequest):
    vector = model.encode([req.text])[0].tolist()
    return {"vector": vector}

@app.get("/health")
def health():
    return {"status": "ok", "profiles_in_cache": len(profile_cache)}

@app.get("/search-profiles")
def search_profiles(demand: str, topK: int = 10, minScore: float = 0.3):
    if not profile_cache:
        return []
    query_vec = model.encode([demand])[0]
    scored = []
    for p in profile_cache:
        v = np.array(p["vector"])
        score = float(np.dot(query_vec, v) / (np.linalg.norm(query_vec) * np.linalg.norm(v) + 1e-9))
        if score < minScore:
            continue
        scored.append({
            "id": p["id"],
            "profileName": p["profileName"],
            "profileData": p["profileData"],
            "photoData": p["photoData"],
            "employeeId": p["employeeId"],
            "active": p["active"],
            "score": round(score, 4),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:topK]

def build_profile_text(profile_data: dict) -> str:
    parts = [
        profile_data.get("title", ""),
        *profile_data.get("keySkills", []),
        *profile_data.get("introduction", []),
        *profile_data.get("areasOfBusiness", []),
    ]
    for proj in profile_data.get("projects", []):
        parts.append(proj.get("title", ""))
        parts.extend(proj.get("bullets", []))
    return " ".join(p for p in parts if p)

@app.on_event("startup")
def load_test_profiles():
    all_profiles = PYTHON_PROFILES + JAVA_PROFILES
    texts = []
    metas = []
    for i, p in enumerate(all_profiles):
        data = json.loads(p["profileData"])
        texts.append(build_profile_text(data))
        metas.append({
            "id": i + 1,
            "profileName": p["profileName"],
            "profileData": p["profileData"],
            "photoData": p.get("photoData"),
            "employeeId": p.get("employeeId", 0),
            "active": p.get("active", True),
            "name": data.get("name", ""),
            "title": data.get("title", ""),
        })
    vectors = model.encode(texts)
    for meta, vec in zip(metas, vectors):
        profile_cache.append({**meta, "vector": vec})
    print(f"[startup] {len(profile_cache)} test profiles embedded into memory")

# ── Test profile seeder ────────────────────────────────────────────────────────
# Run:  python main.py seed --token <JWT>
# Posts 20 test profiles (10 Python, 10 Java) to the backend.

import json

PYTHON_PROFILES = [
    {
        "employeeId": 1, "profileName": "Python ML Engineer",
        "profileData": json.dumps({
            "name": "Alex Turner", "title": "Python Machine Learning Engineer",
            "empId": "T001", "email": "alex.turner@company.com", "mobile": "+1 5551001001", "location": "San Francisco, CA",
            "education": ["B.S. Computer Science, Stanford University"],
            "areasOfBusiness": ["Data Science", "AI/ML"],
            "keySkills": ["Python, TensorFlow, PyTorch, Keras, Scikit-learn", "Data pipelines: Airflow, Spark, Kafka", "Cloud: AWS SageMaker, S3, Lambda", "MLOps: MLflow, Docker, Kubernetes"],
            "introduction": ["5+ years building end-to-end ML pipelines for production systems.", "Specialized in NLP and computer vision model development and deployment.", "Led migration of batch ML jobs to real-time streaming inference on AWS."],
            "projects": [{"title": "Real-time Fraud Detection", "bullets": ["Built Python/Kafka streaming pipeline processing 50K events/sec.", "Trained XGBoost model achieving 99.2% precision, deployed on SageMaker.", "Reduced fraud losses by $2M annually."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 2, "profileName": "Python Data Engineer",
        "profileData": json.dumps({
            "name": "Sophie Park", "title": "Senior Python Data Engineer",
            "empId": "T002", "email": "sophie.park@company.com", "mobile": "+1 5551001002", "location": "Austin, TX",
            "education": ["M.S. Data Engineering, UT Austin"],
            "areasOfBusiness": ["Data Engineering", "Analytics"],
            "keySkills": ["Python, PySpark, Pandas, Dask", "Databases: PostgreSQL, Redshift, Snowflake, DynamoDB", "Orchestration: Airflow, Prefect", "AWS: Glue, EMR, Athena, S3"],
            "introduction": ["Expert in designing scalable data warehouses and ETL pipelines.", "Built petabyte-scale data lakes on AWS for Fortune 500 clients.", "Strong advocate for data quality and automated testing of pipelines."],
            "projects": [{"title": "Enterprise Data Lake Migration", "bullets": ["Migrated 5TB legacy Oracle DW to AWS Redshift using Python/Spark.", "Reduced query time by 80% and cut infrastructure costs by 40%.", "Implemented dbt models for data transformation and lineage tracking."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 3, "profileName": "Python Backend Developer",
        "profileData": json.dumps({
            "name": "Nathan Brooks", "title": "Python Backend Developer",
            "empId": "T003", "email": "nathan.brooks@company.com", "mobile": "+1 5551001003", "location": "Chicago, IL",
            "education": ["B.S. Software Engineering, University of Illinois"],
            "areasOfBusiness": ["Backend Development", "API Services"],
            "keySkills": ["Python, FastAPI, Django, Flask", "Databases: PostgreSQL, Redis, MongoDB", "Message queues: RabbitMQ, Celery", "Docker, Kubernetes, CI/CD with GitHub Actions"],
            "introduction": ["6 years building high-performance REST APIs and microservices in Python.", "Deep expertise in async Python (asyncio, aiohttp) for high-concurrency services.", "Experience with DDD and clean architecture patterns."],
            "projects": [{"title": "Microservices API Platform", "bullets": ["Designed 12 FastAPI microservices handling 1M+ requests/day.", "Implemented JWT auth, rate limiting, and distributed tracing with Jaeger.", "Achieved 99.99% uptime through automated health checks and canary deploys."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 5, "profileName": "Python ML Researcher",
        "profileData": json.dumps({
            "name": "Ryan Choi", "title": "Machine Learning Researcher – Python",
            "empId": "T005", "email": "ryan.choi@company.com", "mobile": "+1 5551001005", "location": "Seattle, WA",
            "education": ["Ph.D. Machine Learning, University of Washington"],
            "areasOfBusiness": ["AI Research", "Deep Learning"],
            "keySkills": ["Python, PyTorch, JAX, HuggingFace Transformers", "LLM fine-tuning, RLHF, RAG architectures", "Research: NLP, computer vision, reinforcement learning", "Cloud GPU: AWS, GCP, Azure ML"],
            "introduction": ["Published researcher with 8 papers in NLP and deep learning.", "Built and fine-tuned large language models for enterprise search applications.", "Led team of 4 ML engineers to deliver production-grade AI features."],
            "projects": [{"title": "Enterprise LLM Fine-tuning", "bullets": ["Fine-tuned LLaMA-2 on domain-specific corpus using LoRA and PEFT.", "Achieved 35% improvement in task-specific accuracy over GPT-4 baseline.", "Deployed model serving with vLLM on Kubernetes for sub-100ms latency."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 10, "profileName": "Python Data Scientist",
        "profileData": json.dumps({
            "name": "Mia Robinson", "title": "Data Scientist – Python & R",
            "empId": "T010", "email": "mia.robinson@company.com", "mobile": "+1 5551001010", "location": "Phoenix, AZ",
            "education": ["M.S. Statistics, Arizona State University"],
            "areasOfBusiness": ["Data Science", "Business Analytics"],
            "keySkills": ["Python, R, Scikit-learn, Statsmodels, Tableau", "Statistical modeling, A/B testing, causal inference", "SQL, Spark, Jupyter, Databricks", "Visualization: Matplotlib, Seaborn, Plotly"],
            "introduction": ["4 years applying statistical modeling and ML to drive business decisions.", "Deep expertise in A/B testing and experiment design at scale.", "Translated complex analytical findings into clear executive narratives."],
            "projects": [{"title": "Customer Churn Prediction", "bullets": ["Built Python ensemble model (XGBoost + Logistic Regression) with 91% AUC.", "Identified top 10 churn drivers, enabling targeted retention campaigns.", "Reduced monthly churn rate by 18% within first quarter of deployment."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 12, "profileName": "Python ML Platform Engineer",
        "profileData": json.dumps({
            "name": "Olivia Harris", "title": "ML Platform Engineer – Python",
            "empId": "T012", "email": "olivia.harris@company.com", "mobile": "+1 5551001012", "location": "Houston, TX",
            "education": ["B.S. Computer Science, Rice University"],
            "areasOfBusiness": ["MLOps", "Platform Engineering"],
            "keySkills": ["Python, MLflow, Kubeflow, Seldon Core", "Feature stores: Feast, Tecton", "Docker, Kubernetes, Helm, Terraform", "CI/CD for ML: GitHub Actions, ArgoCD"],
            "introduction": ["Specialist in MLOps platforms enabling rapid model development and deployment.", "Designed feature store serving 200+ ML models across the organization.", "Passionate about developer experience and reducing time-to-production for ML."],
            "projects": [{"title": "ML Platform Buildout", "bullets": ["Built internal ML platform using Python/Kubeflow supporting 50 data scientists.", "Reduced model deployment time from 2 weeks to 4 hours.", "Implemented automated model monitoring and drift detection with Evidently AI."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 18, "profileName": "Python Cloud Data Engineer",
        "profileData": json.dumps({
            "name": "Charlotte King", "title": "Cloud Data Engineer – Python & Spark",
            "empId": "T018", "email": "charlotte.king@company.com", "mobile": "+1 5551001018", "location": "San Francisco, CA",
            "education": ["B.S. Information Systems, UC Berkeley"],
            "areasOfBusiness": ["Data Engineering", "Cloud"],
            "keySkills": ["Python, Apache Spark, Kafka, Airflow", "AWS: Redshift, Glue, EMR, Kinesis", "Data formats: Parquet, Delta Lake, Iceberg", "Infrastructure: Terraform, Docker"],
            "introduction": ["5 years building real-time and batch data pipelines on AWS.", "Expert in stream processing architectures using Kafka and Spark Structured Streaming.", "Led data platform migration saving $500K/year in infrastructure costs."],
            "projects": [{"title": "Real-time Analytics Pipeline", "bullets": ["Designed Python/Kafka/Spark pipeline ingesting 10M events/day.", "Built Redshift data warehouse powering executive dashboards.", "Reduced data freshness from 24 hours to under 5 minutes."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 1, "profileName": "Python Automation Engineer",
        "profileData": json.dumps({
            "name": "James Nguyen", "title": "Python Automation & DevOps Engineer",
            "empId": "EXT001", "email": "james.nguyen@company.com", "mobile": "+1 5551002001", "location": "Denver, CO",
            "education": ["B.S. Computer Engineering, Colorado State University"],
            "areasOfBusiness": ["DevOps", "Automation"],
            "keySkills": ["Python, Ansible, Terraform, Bash scripting", "CI/CD: Jenkins, GitLab CI, GitHub Actions", "Monitoring: Prometheus, Grafana, ELK Stack", "AWS, Azure infrastructure automation"],
            "introduction": ["DevOps engineer specializing in Python automation for infrastructure management.", "Built self-healing infrastructure systems reducing on-call incidents by 60%.", "Strong background in both development and operations (SRE mindset)."],
            "projects": [{"title": "Infrastructure Automation Platform", "bullets": ["Wrote Python tooling automating provisioning of 500+ AWS resources.", "Reduced environment setup time from 2 days to 20 minutes.", "Implemented chaos engineering tests improving system resilience."]}]
        }),
        "photoData": None, "active": False
    },
    {
        "employeeId": 1, "profileName": "Python NLP Engineer",
        "profileData": json.dumps({
            "name": "Priya Sharma", "title": "NLP Engineer – Python",
            "empId": "EXT002", "email": "priya.sharma@company.com", "mobile": "+1 5551002002", "location": "New York, NY",
            "education": ["M.S. Computational Linguistics, Columbia University"],
            "areasOfBusiness": ["NLP", "AI/ML"],
            "keySkills": ["Python, spaCy, NLTK, HuggingFace, LangChain", "LLMs: GPT-4, Claude, fine-tuning with LoRA", "Vector databases: Pinecone, Weaviate, pgvector", "FastAPI, Docker, AWS Lambda"],
            "introduction": ["NLP specialist with 5 years building conversational AI and text analysis systems.", "Expert in RAG pipelines and LLM application development.", "Delivered chatbot solutions reducing customer support tickets by 45%."],
            "projects": [{"title": "Enterprise RAG Chatbot", "bullets": ["Built Python/LangChain RAG pipeline over 100K internal documents.", "Integrated with GPT-4 and internal vector DB for semantic retrieval.", "Achieved 87% user satisfaction score in production deployment."]}]
        }),
        "photoData": None, "active": False
    },
    {
        "employeeId": 1, "profileName": "Python Full Stack Developer",
        "profileData": json.dumps({
            "name": "Kevin Zhang", "title": "Python Full Stack Developer",
            "empId": "EXT003", "email": "kevin.zhang@company.com", "mobile": "+1 5551002003", "location": "Austin, TX",
            "education": ["B.S. Software Engineering, Texas A&M University"],
            "areasOfBusiness": ["Full Stack", "Web Development"],
            "keySkills": ["Python, Django, FastAPI, React, TypeScript", "PostgreSQL, Redis, Celery, WebSockets", "Docker, AWS (EC2, RDS, S3), CI/CD", "REST APIs, GraphQL"],
            "introduction": ["Full stack developer with Python backend and React frontend expertise.", "Built SaaS platforms from MVP to 50K+ users.", "Strong focus on performance optimization and clean, testable code."],
            "projects": [{"title": "SaaS Analytics Dashboard", "bullets": ["Built Python/Django backend with React frontend for real-time analytics.", "Implemented WebSocket-based live data updates for 10K concurrent users.", "Optimized PostgreSQL queries reducing page load by 70%."]}]
        }),
        "photoData": None, "active": False
    },
]

JAVA_PROFILES = [
    {
        "employeeId": 4, "profileName": "Java Full Stack Developer",
        "profileData": json.dumps({
            "name": "Diana White", "title": "Java Full Stack Developer",
            "empId": "T004", "email": "diana.white@company.com", "mobile": "+1 5551001004", "location": "New York, NY",
            "education": ["B.S. Computer Science, NYU"],
            "areasOfBusiness": ["Full Stack", "Enterprise Java"],
            "keySkills": ["Java, Spring Boot, Spring MVC, Hibernate, JPA", "React, TypeScript, HTML5, CSS3, REST APIs", "Databases: MySQL, PostgreSQL, Oracle", "DevOps: Docker, Jenkins, AWS EC2/RDS"],
            "introduction": ["7 years building enterprise Java applications and full stack web solutions.", "Expert in Spring Boot microservices and React frontend integration.", "Track record of delivering high-quality code in Agile environments."],
            "projects": [{"title": "Banking Portal Modernization", "bullets": ["Led migration of monolithic Java EE app to Spring Boot microservices.", "Built React frontend replacing legacy JSP pages, improving UX scores by 40%.", "Implemented JWT security and OAuth2 for 500K+ banking users."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 7, "profileName": "Java Tech Lead",
        "profileData": json.dumps({
            "name": "Chris Evans", "title": "Java Tech Lead & Architect",
            "empId": "T007", "email": "chris.evans@company.com", "mobile": "+1 5551001007", "location": "Boston, MA",
            "education": ["M.S. Software Engineering, Boston University"],
            "areasOfBusiness": ["Architecture", "Enterprise Java"],
            "keySkills": ["Java, Spring Boot, Spring Cloud, Kafka, gRPC", "Architecture: microservices, event-driven, DDD", "AWS: ECS, RDS, SQS, SNS, CloudFormation", "Leadership: code reviews, mentoring, technical design"],
            "introduction": ["10 years Java experience including 3 years as tech lead for 8-person team.", "Designed event-driven microservices architecture processing 5M events/day.", "Champion of clean code, TDD, and continuous improvement practices."],
            "projects": [{"title": "Event-Driven Order Management System", "bullets": ["Architected Java/Kafka event-driven system replacing legacy Oracle Forms.", "Reduced order processing time from 4 hours to under 30 seconds.", "Mentored 6 junior developers, improving team velocity by 35%."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 8, "profileName": "Java Security Engineer",
        "profileData": json.dumps({
            "name": "Grace Kim", "title": "Java Security & Backend Engineer",
            "empId": "T008", "email": "grace.kim@company.com", "mobile": "+1 5551001008", "location": "Washington, DC",
            "education": ["M.S. Cybersecurity, Georgetown University"],
            "areasOfBusiness": ["Security", "Backend Java"],
            "keySkills": ["Java, Spring Security, Spring Boot, OAuth2, JWT", "Identity: Okta, Keycloak, SAML, OpenID Connect", "AWS: IAM, KMS, Secrets Manager, WAF", "Penetration testing, OWASP top 10, SAST/DAST"],
            "introduction": ["8 years specializing in Java application security and identity management.", "Architected zero-trust security models for financial services clients.", "Certified in AWS Security and CISSP."],
            "projects": [{"title": "Zero-Trust IAM Platform", "bullets": ["Built Java/Spring Security platform managing 2M+ user identities.", "Implemented fine-grained RBAC and ABAC using Keycloak and custom Java policies.", "Passed PCI-DSS Level 1 audit with zero findings."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 11, "profileName": "Java Microservices Developer",
        "profileData": json.dumps({
            "name": "Ethan Scott", "title": "Java Microservices & Kafka Engineer",
            "empId": "T011", "email": "ethan.scott@company.com", "mobile": "+1 5551001011", "location": "Los Angeles, CA",
            "education": ["B.S. Computer Engineering, UCLA"],
            "areasOfBusiness": ["Microservices", "Streaming"],
            "keySkills": ["Java, Spring Boot, Spring Cloud, Apache Kafka", "Service mesh: Istio, Envoy", "AWS: EKS, MSK, RDS, ElastiCache", "Observability: Prometheus, Grafana, Zipkin"],
            "introduction": ["6 years building distributed Java microservices with Kafka event streaming.", "Expert in service mesh patterns and distributed system observability.", "Delivered zero-downtime migrations of legacy systems to cloud-native architecture."],
            "projects": [{"title": "Retail Inventory Streaming Platform", "bullets": ["Built 15 Java Spring Boot microservices communicating via Kafka.", "Implemented event sourcing and CQRS patterns for inventory tracking.", "System handles 2M inventory updates/day with sub-second consistency."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 14, "profileName": "Java Backend Developer",
        "profileData": json.dumps({
            "name": "Emma Lewis", "title": "Java Backend Developer",
            "empId": "T014", "email": "emma.lewis@company.com", "mobile": "+1 5551001014", "location": "Charlotte, NC",
            "education": ["B.S. Information Technology, UNC Charlotte"],
            "areasOfBusiness": ["Backend Development", "Enterprise Java"],
            "keySkills": ["Java, Spring Boot, Hibernate, JPA, REST APIs", "Databases: MySQL, PostgreSQL, SQL Server", "Testing: JUnit5, Mockito, TestContainers", "CI/CD: Jenkins, Maven, SonarQube"],
            "introduction": ["4 years developing robust Java backend services for enterprise clients.", "Strong expertise in JPA/Hibernate performance tuning and SQL optimization.", "Committed to high test coverage and code quality standards."],
            "projects": [{"title": "Healthcare Claims Processing API", "bullets": ["Built Java/Spring Boot REST API processing 100K insurance claims/day.", "Optimized Hibernate queries reducing database load by 55%.", "Achieved 95% unit test coverage, zero critical bugs in 18 months."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 17, "profileName": "Java DevOps Engineer",
        "profileData": json.dumps({
            "name": "James Allen", "title": "Java & DevOps Engineer",
            "empId": "T017", "email": "james.allen@company.com", "mobile": "+1 5551001017", "location": "New York, NY",
            "education": ["B.S. Computer Science, Rutgers University"],
            "areasOfBusiness": ["DevOps", "Java"],
            "keySkills": ["Java, Spring Boot, Docker, Kubernetes, Jenkins", "Infrastructure: Terraform, Ansible, Helm", "AWS: EKS, ECR, CodePipeline, CloudWatch", "Monitoring: Datadog, PagerDuty, ELK"],
            "introduction": ["5 years bridging Java development and DevOps for enterprise teams.", "Built CI/CD pipelines reducing release cycles from monthly to daily.", "Expert in containerizing Spring Boot applications for Kubernetes deployment."],
            "projects": [{"title": "Java CI/CD Platform", "bullets": ["Designed Jenkins pipeline automating build/test/deploy for 30 Java microservices.", "Containerized all services with Docker, deployed on AWS EKS.", "Reduced deployment failures by 90% through automated smoke tests and rollbacks."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 19, "profileName": "Java Spring Boot Developer",
        "profileData": json.dumps({
            "name": "Benjamin Wright", "title": "Java Spring Boot Developer",
            "empId": "T019", "email": "benjamin.wright@company.com", "mobile": "+1 5551001019", "location": "Chicago, IL",
            "education": ["B.S. Computer Science, University of Chicago"],
            "areasOfBusiness": ["Backend Development", "REST APIs"],
            "keySkills": ["Java, Spring Boot, Spring MVC, Spring Data, REST", "SQL: MySQL, PostgreSQL, H2", "Testing: JUnit, Mockito, Spring Boot Test", "Tools: Maven, Git, IntelliJ, Postman"],
            "introduction": ["2 years focused Java Spring Boot developer eager to grow in microservices.", "Strong foundation in RESTful API design and database integration.", "Quick learner committed to best practices and clean code."],
            "projects": [{"title": "Employee Management REST API", "bullets": ["Built Spring Boot REST API with full CRUD, pagination, and search.", "Integrated Spring Security with JWT authentication.", "Wrote comprehensive JUnit/Mockito test suite achieving 88% coverage."]}]
        }),
        "photoData": None, "active": True
    },
    {
        "employeeId": 1, "profileName": "Java Cloud Architect",
        "profileData": json.dumps({
            "name": "Michael Torres", "title": "Java Cloud Architect – AWS",
            "empId": "EXT004", "email": "michael.torres@company.com", "mobile": "+1 5551002004", "location": "Dallas, TX",
            "education": ["M.S. Computer Science, UT Dallas"],
            "areasOfBusiness": ["Cloud Architecture", "Java"],
            "keySkills": ["Java, Spring Boot, Spring Cloud, AWS Lambda", "Serverless: AWS SAM, Step Functions, API Gateway", "AWS Certified Solutions Architect Professional", "Event-driven: SQS, SNS, EventBridge, Kinesis"],
            "introduction": ["9 years Java architect with deep AWS expertise.", "Designed serverless Java architectures reducing infrastructure costs by 65%.", "Led cloud migration of 40+ enterprise Java applications."],
            "projects": [{"title": "Serverless Java Migration", "bullets": ["Migrated 8 Spring Boot services to AWS Lambda reducing costs by $200K/year.", "Designed event-driven architecture using SQS/SNS and Java Lambda handlers.", "Achieved 99.99% availability with zero server management overhead."]}]
        }),
        "photoData": None, "active": False
    },
    {
        "employeeId": 1, "profileName": "Java Performance Engineer",
        "profileData": json.dumps({
            "name": "Linda Chen", "title": "Java Performance & Scalability Engineer",
            "empId": "EXT005", "email": "linda.chen@company.com", "mobile": "+1 5551002005", "location": "San Jose, CA",
            "education": ["M.S. Computer Engineering, San Jose State University"],
            "areasOfBusiness": ["Performance Engineering", "Java"],
            "keySkills": ["Java, JVM tuning, GC optimization, profiling", "Tools: JProfiler, YourKit, async-profiler, JMeter", "Concurrency: CompletableFuture, reactive programming (Project Reactor)", "Caching: Redis, Hazelcast, Ehcache"],
            "introduction": ["Expert in Java application performance tuning and scalability engineering.", "Reduced JVM memory footprint and GC pauses across 20+ production services.", "Speaker at JavaOne on JVM tuning best practices."],
            "projects": [{"title": "Trading Platform Latency Optimization", "bullets": ["Profiled and optimized Java trading engine reducing P99 latency from 50ms to 2ms.", "Tuned G1GC and eliminated major GC pauses in latency-sensitive services.", "Introduced reactive programming model increasing throughput by 300%."]}]
        }),
        "photoData": None, "active": False
    },
    {
        "employeeId": 1, "profileName": "Java Android Developer",
        "profileData": json.dumps({
            "name": "Samuel Park", "title": "Java Android & Backend Developer",
            "empId": "EXT006", "email": "samuel.park@company.com", "mobile": "+1 5551002006", "location": "Atlanta, GA",
            "education": ["B.S. Computer Science, Georgia Tech"],
            "areasOfBusiness": ["Mobile", "Backend Java"],
            "keySkills": ["Java, Android SDK, Kotlin, Retrofit, Room", "Spring Boot, REST APIs, Firebase", "AWS: Amplify, Lambda, Cognito", "Testing: Espresso, JUnit, Robolectric"],
            "introduction": ["5 years Java developer spanning Android mobile and Spring Boot backend.", "Shipped 6 Android apps with 4.5+ star ratings on Google Play.", "Strong in full mobile-to-backend feature delivery."],
            "projects": [{"title": "Retail Mobile App", "bullets": ["Built Java/Android shopping app with Spring Boot backend for 500K users.", "Implemented offline-first architecture using Room and sync with REST API.", "Reduced app crash rate to 0.1% through rigorous testing and monitoring."]}]
        }),
        "photoData": None, "active": False
    },
]


def seed_test_profiles(base_url: str, token: str):
    import urllib.request
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    all_profiles = PYTHON_PROFILES + JAVA_PROFILES
    success, failed = 0, 0

    for p in all_profiles:
        pdata = json.loads(p["profileData"])
        name = pdata.get("name", "Unknown")

        # ── Step 1: create Employee ──────────────────────────────────────────
        emp_body = json.dumps({
            "employeeId": pdata.get("empId", f"SEED_{success + 1}"),
            "name": name,
            "email": pdata.get("email", ""),
            "location": pdata.get("location", ""),
            "jobLevel": pdata.get("title", ""),
            "status": "Bench",
            "daysOnBench": 30,
        }).encode()
        try:
            emp_req = urllib.request.Request(
                f"{base_url}/api/employees", data=emp_body, headers=headers, method="POST"
            )
            with urllib.request.urlopen(emp_req) as resp:
                emp_result = json.loads(resp.read())
            db_employee_id = emp_result["id"]
            print(f"  ✓ Employee: {name} (DB id={db_employee_id})")
        except Exception as e:
            print(f"  ✗ Employee {name} — {e}")
            failed += 1
            continue

        # ── Step 2: create EmployeeProfile linked to the new employee ────────
        prof_body = json.dumps({
            "employeeId": db_employee_id,
            "profileName": p["profileName"],
            "profileData": p["profileData"],
            "photoData": p.get("photoData"),
            "active": p.get("active", True),
        }).encode()
        try:
            prof_req = urllib.request.Request(
                f"{base_url}/api/employee-profiles", data=prof_body, headers=headers, method="POST"
            )
            urllib.request.urlopen(prof_req)
            print(f"    ✓ Profile: {p['profileName']}")
            success += 1
        except Exception as e:
            print(f"    ✗ Profile {p['profileName']} — {e}")
            failed += 1

    print(f"\nDone: {success} employee+profile pairs created, {failed} failed.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)