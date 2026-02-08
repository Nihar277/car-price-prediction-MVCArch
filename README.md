# Car Price Prediction MVC Application

A web application built with ASP.NET Core MVC (.NET 8.0) that predicts car prices using machine learning models. The application features a user-friendly interface for inputting car specifications and receiving price predictions.

## 📋 Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Running the Application](#running-the-application)
- [Configuration](#configuration)
- [Technologies Used](#technologies-used)
- [Recommendations](#recommendations)

## ✨ Features

- **Car Price Prediction**: Predict car prices based on various specifications
- **AI-Powered Predictions**: Utilizes machine learning models for accurate price estimation
- **User-Friendly Interface**: Clean and intuitive MVC-based web interface
- **Database Integration**: PostgreSQL database for data storage
- **Session Management**: Secure session handling for user interactions

## 📦 Requirements

### System Requirements

- **.NET SDK 8.0** or higher
- **PostgreSQL** database server
- **Python 3.8+** (for ML components)
- **Visual Studio 2022** or **Visual Studio Code** (recommended)
- **Git** (for version control)

### Software Dependencies

#### .NET Dependencies
- Microsoft.AspNetCore.Http (v2.3.0)
- Npgsql (v9.0.4) - PostgreSQL data provider

#### Python Dependencies (ML Component)
- fastapi==0.104.1
- uvicorn==0.24.0
- pandas==2.1.3
- numpy==1.26.2
- scikit-learn==1.3.2
- pydantic==2.5.0
- python-multipart==0.0.6

![Requirements](MVC/wwwroot/Images/docs/requirements.png)

## 📁 Project Structure

```
Car-Price-Prediction_MVC/
├── MVC/                          # Main ASP.NET Core MVC application
│   ├── Controllers/              # MVC Controllers
│   ├── Models/                   # Data models
│   ├── Views/                    # Razor views
│   ├── wwwroot/                  # Static files (CSS, JS, Images)
│   │   ├── Images/
│   │   │   ├── cars/            # Car images (excluded from Git)
│   │   │   └── docs/            # Documentation images
│   │   ├── css/                 # Stylesheets
│   │   └── js/                  # JavaScript files
│   ├── Program.cs               # Application entry point
│   └── appsettings.json         # Configuration file
├── ML/                          # Machine Learning components
│   ├── data/                    # Training datasets
│   ├── car_images/              # Car image dataset
│   ├── train_model.py           # Model training script
│   ├── main.py                  # FastAPI application
│   └── requirements.txt         # Python dependencies
└── README.md                    # This file
```

## 🚀 Setup and Installation

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Car-Price-Prediction_MVC
```

### Step 2: Database Setup

1. Install PostgreSQL if not already installed
2. Create a new database for the application
3. Update the connection string in `MVC/appsettings.json`:

```json
{
  "ConnectionStrings": {
    "DefaultConnection": "Server=your_server;Port=5432;Database=your_database;User Id=your_user;Password=your_password;"
  }
}
```

### Step 3: Install .NET Dependencies

The .NET dependencies are automatically restored when you build the project. You can also manually restore them:

```bash
cd MVC
dotnet restore
```

### Step 4: Setup Python ML Environment (Optional)

If you need to run or retrain the ML models:

```bash
cd ML
python -m venv venv
venv\Scripts\activate  # On Windows
# or
source venv/bin/activate  # On Linux/Mac

pip install -r requirements.txt
```

## ▶️ Running the Application

### Running the .NET MVC Application

1. **Using Visual Studio:**
   - Open `Car-Price-Prediction_MVC.sln` in Visual Studio
   - Set `MVC` as the startup project
   - Press `F5` or click "Run"

2. **Using Command Line:**
   ```bash
   cd MVC
   dotnet run
   ```

3. **Using Visual Studio Code:**
   - Open the project folder in VS Code
   - Press `F5` or use the terminal:
   ```bash
   cd MVC
   dotnet run
   ```

The application will start and be available at:
- **HTTP**: `http://localhost:5000`
- **HTTPS**: `https://localhost:5001`

### Running the ML API (if needed)

If you need to run the FastAPI ML service separately:

```bash
cd ML
python main.py
# or
uvicorn main:app --reload
```

The ML API will typically run on `http://localhost:8000`

## ⚙️ Configuration

### Application Settings

Edit `MVC/appsettings.json` to configure:

- **Connection Strings**: Update PostgreSQL connection details
- **Logging**: Configure log levels
- **Allowed Hosts**: Configure allowed hostnames

### Development vs Production

- `appsettings.json` - Production settings
- `appsettings.Development.json` - Development-specific settings

## 🛠️ Technologies Used

- **Backend Framework**: ASP.NET Core MVC 8.0
- **Database**: PostgreSQL
- **ORM/Data Access**: Npgsql
- **Frontend**: Razor Views, Bootstrap, jQuery
- **Machine Learning**: Python, FastAPI, scikit-learn, pandas
- **Session Management**: ASP.NET Core Session

## 💡 Recommendations

![Recommendations](MVC/wwwroot/Images/docs/recomend.png)

### Development Recommendations

1. **Environment Variables**: Use environment variables or User Secrets for sensitive configuration (database passwords, API keys)
2. **Error Handling**: Implement comprehensive error handling and logging
3. **Security**: 
   - Use HTTPS in production
   - Implement proper authentication and authorization
   - Sanitize user inputs
4. **Performance**:
   - Implement caching where appropriate
   - Optimize database queries
   - Use async/await for I/O operations
5. **Testing**: Add unit tests and integration tests
6. **Documentation**: Keep code documentation up to date

### Deployment Recommendations

1. **Production Configuration**: 
   - Update `appsettings.json` with production database connection
   - Set proper logging levels
   - Configure HTTPS redirects
2. **Database**: 
   - Use connection pooling
   - Implement database migrations
   - Regular backups
3. **Monitoring**: 
   - Set up application monitoring
   - Log important events
   - Monitor performance metrics

### Code Quality

1. Follow C# coding conventions
2. Use dependency injection properly
3. Implement repository pattern if needed
4. Keep controllers thin, move business logic to services

## 📝 Notes

- Car images in `wwwroot/Images/cars/` are excluded from Git to reduce repository size
- The ML model files (`.pkl`) should be included if they're part of the deployment
- Update the database connection string before running the application

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

**Note**: Make sure to update the database connection string and install all required dependencies before running the application.

