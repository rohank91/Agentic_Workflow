import sqlite3
import json
from datetime import datetime
from typing import List, Optional, Tuple
from difflib import SequenceMatcher
import re

class FailedQueryLogger:
    def __init__(self, db_path: str = "failed_queries.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the SQLite database and create table if it doesn't exist"""

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS failed_queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                user_query TEXT NOT NULL,
                normalized_query TEXT NOT NULL,
                failure_type TEXT NOT NULL,
                occurrence_count INTEGER DEFAULT 1
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def normalize_query(self, query: str) -> str:
        """Normalize query for similarity comparison"""

        normalized = query.lower()
        
        # Remove extra spaces and punctuation
        normalized = re.sub(r'[^\w\s]', ' ', normalized)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        # Remove common stop words that don't affect meaning
        stop_words = {'how', 'can', 'i', 'do', 'the', 'a', 'an', 'is', 'are', 'what', 'where', 'when', 'why'}
        words = normalized.split()
        words = [word for word in words if word not in stop_words]
        
        return ' '.join(words)
    
    def calculate_similarity(self, query1: str, query2: str) -> float:
        """Calculate similarity between two queries"""

        normalized1 = self.normalize_query(query1)
        normalized2 = self.normalize_query(query2)
        
        return SequenceMatcher(lambda x: x == " ", normalized1, normalized2).ratio()
    
    def find_similar_query(self, user_query: str, similarity_threshold: float = 0.60) -> Optional[Tuple[int, str]]:
        """Find if a similar query already exists in database"""

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all existing queries
        cursor.execute('SELECT id, user_query, normalized_query FROM failed_queries')
        existing_queries = cursor.fetchall()
        conn.close()
        
        normalized_new = self.normalize_query(user_query)
        
        best_match = None
        best_similarity = 0
        
        for query_id, original_query, normalized_existing in existing_queries:
            # Calculate similarity with normalized queries
            similarity = SequenceMatcher(lambda x: x == " ", normalized_new, normalized_existing).ratio()
            
            if similarity > similarity_threshold and similarity > best_similarity:
                best_similarity = similarity
                best_match = (query_id, original_query)
        
        return best_match
    
    def _determine_failure_type(self, matched_keywords: List[str]) -> str:
        """Determine the type of failure based on matched keywords"""

        keyword_mapping = {
            "rephrase your question": "Invalid_Input",
            "no results found": "SQL or RAG",
            "outside my area": "Invalid_Input",
            "unable to find" : "SQL or RAG"
        }
        
        for keyword in matched_keywords:
            for key, failure_type in keyword_mapping.items():
                if key.lower() in keyword.lower():
                    return failure_type
        
        return "GENERAL_FAILURE"
    
    def save_failed_query(self, 
                         user_query: str,  
                         matched_keywords: List[str],
                         similarity_threshold: float = 0.60):
        """Save a failed query to the database or update existing similar query"""
        
        # Check for similar existing query
        similar_match = self.find_similar_query(user_query, similarity_threshold)
        
        if similar_match:
            return self._update_existing_query(similar_match, user_query, matched_keywords)
        else:
            return self._create_new_query(user_query, matched_keywords)
    
    def _create_new_query(self, user_query: str, matched_keywords: List[str]) -> Optional[int]:
        """Create a new query entry"""

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            failure_type = self._determine_failure_type(matched_keywords)
            normalized_query = self.normalize_query(user_query)
            current_time = datetime.now()
            
            cursor.execute('''
                INSERT INTO failed_queries 
                (timestamp, user_query, normalized_query, failure_type, occurrence_count)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                current_time,
                user_query,
                normalized_query,
                failure_type,
                1
            ))
            
            conn.commit()
            query_id = cursor.lastrowid
            print(f"✅ New failed query logged: '{user_query[:50]}...' | Type: {failure_type} | ID: {query_id}")
            return query_id
            
        except Exception as e:
            print(f"Error saving new failed query: {e}")
            return None
        
        finally:
            conn.close()
    
    def _update_existing_query(self, similar_match: Tuple[int, str], user_query: str, 
                              matched_keywords: List[str]) -> Optional[int]:
        """Update existing similar query with new occurrence"""
        query_id, existing_query = similar_match
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Get current count
            cursor.execute('SELECT occurrence_count FROM failed_queries WHERE id = ?', (query_id,))
            result = cursor.fetchone()
            
            if not result:
                return None
                
            current_count = result[0]
            
            # Update the record
            cursor.execute('''
                UPDATE failed_queries 
                SET occurrence_count = occurrence_count + 1,
                    timestamp = ?
                WHERE id = ?
            ''', (datetime.now(), query_id))
            
            conn.commit()
            
            new_count = current_count + 1
            similarity = self.calculate_similarity(existing_query, user_query)
            
            print(f"🔄 Updated existing query (ID: {query_id}): '{existing_query[:50]}...'")
            print(f"   Similar new query: '{user_query[:50]}...' (Similarity: {similarity:.2f})")
            print(f"   Occurrence count: {current_count} → {new_count}")
            
            return query_id
            
        except Exception as e:
            print(f"Error updating existing query: {e}")
            return None
        finally:
            conn.close()
    
    def check_and_save_query(self, 
                            user_query: str, 
                            system_response: str,
                            failure_keywords: List[str]) -> bool:
        """Check if response contains failure keywords and save if it does"""
        
        response_lower = system_response.lower()
        matched_keywords = []
        
        for keyword in failure_keywords:
            if keyword.lower() in response_lower:
                matched_keywords.append(keyword)
        
        # If any keywords matched, save the query
        if matched_keywords:
            self.save_failed_query(
                user_query=user_query,
                matched_keywords=matched_keywords
            )
            return True
        
        return False
    
    
    # def get_recent_failures(self, days: int = 7, limit: int = 50) -> List[dict]:
    #     """Get recent failed queries"""
    #     conn = sqlite3.connect(self.db_path)
    #     cursor = conn.cursor()
        
    #     cursor.execute('''
    #         SELECT id, timestamp, user_query, normalized_query, failure_type, occurrence_count
    #         FROM failed_queries 
    #         WHERE DATE(timestamp) >= date('now', '-{} days')
    #         ORDER BY occurrence_count DESC, timestamp DESC 
    #         LIMIT ?
    #     '''.format(days), (limit,))
        
    #     results = cursor.fetchall()
    #     conn.close()
        
    #     return [
    #         {
    #             "id": row[0],
    #             "timestamp": row[1], 
    #             "user_query": row[2],
    #             "normalized_query": row[3],
    #             "failure_type": row[4],
    #             "occurrence_count": row[5]
    #         }
    #         for row in results
    #     ]

    # =====================================================================
    
    # def get_failure_statistics(self) -> dict:
    #     """Get statistics about failed queries"""
    #     conn = sqlite3.connect(self.db_path)
    #     cursor = conn.cursor()
        
    #     cursor.execute("SELECT SUM(occurrence_count) FROM failed_queries")
    #     total_failures = cursor.fetchone()[0] or 0
        
    #     cursor.execute("SELECT COUNT(*) FROM failed_queries")
    #     unique_queries = cursor.fetchone()[0]
        
    #     # Failures by type
    #     cursor.execute('''
    #         SELECT failure_type, SUM(occurrence_count) as total_count
    #         FROM failed_queries 
    #         GROUP BY failure_type 
    #         ORDER BY total_count DESC
    #     ''')
    #     failures_by_type = dict(cursor.fetchall())
        
    #     # Recent failures (last 7 days)
    #     cursor.execute('''
    #         SELECT SUM(occurrence_count) FROM failed_queries 
    #         WHERE DATE(timestamp) >= date('now', '-7 days')
    #     ''')
    #     recent_failures = cursor.fetchone()[0] or 0
        
    #     # Most common failed queries
    #     cursor.execute('''
    #         SELECT user_query, occurrence_count
    #         FROM failed_queries 
    #         ORDER BY occurrence_count DESC 
    #         LIMIT 10
    #     ''')
    #     common_failures = cursor.fetchall()
        
    #     conn.close()
        
    #     return {
    #         "total_failures": total_failures,
    #         "unique_queries": unique_queries,
    #         "failures_by_type": failures_by_type,
    #         "recent_failures_7_days": recent_failures,
    #         "most_common_failures": [{"query": q, "count": c} for q, c in common_failures]
    #     }

    # =====================================================================
    
    # def get_top_repeated_queries(self, limit: int = 20) -> List[dict]:
    #     """Get queries that have been asked multiple times"""

    #     conn = sqlite3.connect(self.db_path)
    #     cursor = conn.cursor()
        
    #     cursor.execute('''
    #         SELECT id, user_query, normalized_query, occurrence_count, timestamp, failure_type
    #         FROM failed_queries 
    #         WHERE occurrence_count > 1
    #         ORDER BY occurrence_count DESC 
    #         LIMIT ?
    #     ''', (limit,))
        
    #     results = cursor.fetchall()
    #     conn.close()
        
    #     return [
    #         {
    #             "id": row[0],
    #             "user_query": row[1],
    #             "normalized_query": row[2],
    #             "occurrence_count": row[3],
    #             "last_occurrence": row[4],
    #             "failure_type": row[5]
    #         }
    #         for row in results
    #     ]
    
    # def view_all_queries(self) -> List[dict]:
    #     """Get all queries from database"""

    #     conn = sqlite3.connect(self.db_path)
    #     cursor = conn.cursor()
        
    #     cursor.execute('''
    #         SELECT id, timestamp, user_query, normalized_query, failure_type, occurrence_count
    #         FROM failed_queries 
    #         ORDER BY occurrence_count DESC
    #     ''')
        
    #     results = cursor.fetchall()
    #     conn.close()
        
    #     return [
    #         {
    #             "id": row[0],
    #             "timestamp": row[1],
    #             "user_query": row[2],
    #             "normalized_query": row[3],
    #             "failure_type": row[4],
    #             "occurrence_count": row[5]
    #         }
    #         for row in results
    #     ]