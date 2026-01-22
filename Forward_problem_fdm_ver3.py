import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg
import pickle
import matplotlib.pyplot as plt
import time
'''This forward problem, 
addressed using the finite difference method in the final numerical solution assignment, 
shares the same design as in the finite element method.'''
'''u=np.sin(pi*x)*np.sin(np.pi*y)exp(-x-y)'''

'''Here, f satisfies the equation Au + f = 0. 
When applying the steepest descent method, remember to use -f instead'''
def set_f(m,lamda,miu):
    '''The origin of the coordinates is at the bottom-left corner,
             where i represents the corresponding row number and j
             represents the corresponding column number.
             Natural ordering for the unknowns is used'''
    f=np.zeros(2*(m**2))
    f1=np.zeros(m**2)
    h=1.0/(m+1)
    for k in np.arange(m**2):
        i=k%m+1
        j=(k-k%m)/m+1
        y=i*h
        x=j*h

        f1[k]=-((lamda+2.0*miu)*((1.0-np.pi**2)*np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)-2.0*np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y))+
            miu*((1.0-np.pi**2)*np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)-2.0*np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)*np.exp(-x-y))+
            (lamda+miu)*((np.pi**2)*np.cos(np.pi*x)*np.cos(np.pi*y)*np.exp(-x-y)-np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)-
                                      np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)*np.exp(-x-y)+np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)))
    f[:m**2]=f1
    f[m**2:]=f1
    f=f*(h**2)
    return f


'''Computation of the exact solution '''
def exact_solution(m):
    u_exact=np.zeros(2*(m**2))
    u_exact_1=np.zeros(m**2)
    h = 1.0 / (m + 1)
    for k in np.arange(m ** 2):
        i = k % m + 1
        j = (k - k % m)/m + 1
        y = i * h
        x = j * h

        u_exact_1[k]=np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)
    u_exact[:m**2]=u_exact_1
    u_exact[m**2:]=u_exact_1
    return u_exact


'''Computation of the L2_norm'''
def L_2_norm(m,u):
    h=1.0/(m+1)
    norm=(h**2)*np.dot(u,u)
    norm=np.sqrt(norm)
    return norm
def L_infinity_norm(m,u):
    norm=0.0
    for i in np.arange(m**2):
        value=(np.fabs(u[i])+np.fabs(u[i+m**2]))
        if value>norm:
            norm=value
    return norm
def set_matrix_A1(m,miu):
    A1=np.zeros((m**2,m**2))
    A1[0:m,0:m]=-4.0*np.eye(m)+np.diag(np.ones(m-1),1)+np.diag(np.ones(m-1),-1)
    A1[0:m,m:2*m]=np.eye(m)
    for i in np.arange(m-2):
        A1[(i+1)*m:(i+2)*m,(i+1)*m:(i+2)*m]=-4.0*np.eye(m)+np.diag(np.ones(m-1),1)+np.diag(np.ones(m-1),-1)
        A1[(i+1)*m:(i+2)*m,(i+2)*m:(i+3)*m]=np.eye(m)
        A1[(i+1)*m:(i+2)*m,i*m:(i+1)*m]=np.eye(m)
    A1[m*(m-1):,m*(m-2):m*(m-1)]=np.eye(m)
    A1[m*(m-1):,m*(m-1):]=-4.0*np.eye(m)+np.diag(np.ones(m-1),1)+np.diag(np.ones(m-1),-1)
    for i in np.arange(m**2):
        A1[i,:]=A1[i,:]*miu[i]
    return A1

def set_matrix_A2(m,lamda,miu):
    A2=np.zeros((m**2,m**2))
    A2[:m,:m]=-2.0*np.eye(m)
    A2[:m,m:2*m]=np.eye(m)
    for i in np.arange(m-2):
        A2[(i+1)*m:(i+2)*m,(i+1)*m:(i+2)*m]=-2.0*np.eye(m)
        A2[(i+1)*m:(i+2)*m,i*m:(i+1)*m]=np.eye(m)
        A2[(i+1)*m:(i+2)*m,(i+2)*m:(i+3)*m]=np.eye(m)
    A2[m*(m-1):,m*(m-2):m*(m-1)]=np.eye(m)
    A2[m*(m-1):,m*(m-1):]=-2.0*np.eye(m)
    for i in np.arange(m**2):
        A2[i,:]=A2[i,:]*(miu[i]+lamda[i])
    return A2

def set_matrix_A3(m,lamda,miu):
    A3=np.zeros((m**2,m**2))
    A3[:m-1,m+1:2*m]=np.eye(m-1)
    A3[1:m,m:(2*m-1)]=A3[1:m,m:(2*m-1)]-np.eye(m-1)
    for i in np.arange(m-2):
        A3[(i+1)*m:(i+2)*m-1,(i+2)*m+1:(i+3)*m]=np.eye(m-1)
        A3[(i+1)*m+1:(i+2)*m,(i+2)*m:((i+3)*m-1)]=A3[(i+1)*m+1:(i+2)*m,(i+2)*m:((i+3)*m-1)]-np.eye(m-1)
        A3[(i+1)*m:(i+2)*m-1,i*m+1:(i+1)*m]=A3[(i+1)*m:(i+2)*m-1,i*m+1:(i+1)*m]-np.eye(m-1)
        A3[(i+1)*m+1:(i+2)*m,i*m:(i+1)*m-1]=A3[(i+1)*m+1:(i+2)*m,i*m:(i+1)*m-1]+np.eye(m-1)
    A3[m*(m-1):m**2-1,(m-1)**2:m*(m-1)]=-np.eye(m-1)
    A3[m*(m-1)+1:m**2,m*(m-2):m**2-m-1]=A3[m*(m-1)+1:m**2,m*(m-2):m**2-m-1]+np.eye(m-1)
    for i in np.arange(m**2):
        A3[i,:]=A3[i,:]*(lamda[i]+miu[i])
    A3=0.25*A3
    return A3


def concatenation_matrix(m,lamda,miu):
    A=np.zeros(((m**2)*2,(m**2)*2))
    A1=set_matrix_A1(m,miu)
    A2=set_matrix_A2(m,lamda,miu)
    A3=set_matrix_A3(m,lamda,miu)
    A[:(m**2),:(m**2)]=(A1+A2)
    A[:(m**2),(m**2):]=A3
    A[(m**2):,:(m**2)]=A3
    A[(m**2):,(m**2):]=(A1+A2)
    return A





def A_dot_x(m,A,x):
    '''because A is sparse, and the locations of non-zero elements are known,so one can simplify the computation'''
    result=np.zeros(2*(m**2))
    for i in np.arange(2*(m**2)):
        if i==0:
            result[i]=A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i+m]*x[i+m]+A[i,i+m**2+m-1]*x[i+m**2+m-1]+A[i,i+m**2+m+1]*x[i+m**2+m+1]
        if i>=1 and i<=m-1:
            result[i]=(A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i+m]*x[i+m]+
                       A[i,i+m**2+m-1]*x[i+m**2+m-1]+A[i,i+m**2+m+1]*x[i+m**2+m+1])
        if i>=m and i<=(m**2-m-2):
            result[i]=(A[i,i-m]*x[i-m]+A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i+m]*x[i+m]+A[i,i-m-1+m**2]*x[i-m-1+m**2]
                       +A[i,i-m+1+m**2]*x[i-m+1+m**2]+A[i,i+m-1+m**2]*x[i+m-1+m**2]+A[i,i+m+1+m**2]*x[i+m+1+m**2])
        if i==(m**2-m-1):
            result[i]=(A[i,i-m]*x[i-m]+A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i+m]*x[i+m]+A[i,i-m-1+m**2]*x[i-m-1+m**2]
                       +A[i,i-m+1+m**2]*x[i-m+1+m**2]+A[i,i+m-1+m**2]*x[i+m-1+m**2])
        if i>=m**2-m and i<=m**2-2:
            result[i]=(A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i-m]*x[i-m]+A[i,i-m-1+m**2]*x[i-m-1+m**2]+
                       A[i,i-m+1+m**2]*x[i-m+1+m**2])
        if i==(m**2-1):
            result[i]=A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i-m]*x[i-m]+A[i,i-m-1+m**2]*x[i-m-1+m**2]+A[i,i-m+1+m**2]*x[i-m+1+m**2]
        if i==m**2:
            result[i] = A[i, i] * x[i] + A[i, i + 1] * x[i + 1] + A[i, i + m] * x[i + m] + A[i, i - m ** 2 + m - 1] * x[
                i - m ** 2 + m - 1] + A[i, i - m ** 2 + m + 1] * x[i - m ** 2 + m + 1]
        if i>=m**2+1 and i<=m**2+m-1:
            result[i]=(A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i+m]*x[i+m]+
                       A[i,i-m**2+m-1]*x[i-m**2+m-1]+A[i,i-m**2+m+1]*x[i-m**2+m+1])
        if i>=m**2+m and i<=(2*(m**2)-m-1):
            result[i]=(A[i,i-m]*x[i-m]+A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i+m]*x[i+m]+A[i,i-m-1-m**2]*x[i-m-1-m**2]
                       +A[i,i-m+1-m**2]*x[i-m+1-m**2]+A[i,i+m-1-m**2]*x[i+m-1-m**2]+A[i,i+m+1-m**2]*x[i+m+1-m**2])
        if i>=2*(m**2)-m and i<=2*(m**2)-2:
            result[i]=(A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i+1]*x[i+1]+A[i,i-m]*x[i-m]+A[i,i-m-1-m**2]*x[i-m-1-m**2]+
                       A[i,i-m+1-m**2]*x[i-m+1-m**2])
        if i==(2*(m**2)-1):
            result[i]=A[i,i-1]*x[i-1]+A[i,i]*x[i]+A[i,i-m]*x[i-m]+A[i,i-m-1-m**2]*x[i-m-1-m**2]+A[i,i-m+1-m**2]*x[i-m+1-m**2]
    return result



if __name__=='__main__':
    n0=5
    L2_error_array = np.zeros(n0)
    L_infinity_error_array = np.zeros(n0)
    L2_relative_error = np.zeros(n0)
    L_infinity_relative_error_array = np.zeros(n0)
    h_array = []
    time_array=[]
    '''The values of n range from 4 to 2 raised to the power of n0-2.'''
    for n in np.arange(3,3+n0):
        start_time = time.time()
        m=np.power(2,n)-1
        h_array = np.append(h_array, 1.0 / np.power(2, n))
        # lamda=np.random.random(m**2)
        # miu=np.random.random(m**2)
        lamda=-1.0*np.ones(m**2)
        miu=1.0*np.ones(m**2)
        lambda_=-1.0

        miu_=1.0
        A=concatenation_matrix(m,lamda,miu)
        ''''''
        f=set_f(m,lambda_,miu_)
        #u_numerical=steepest_descent(A,-f,m)
        u_numerical=np.dot(np.linalg.inv(A),-f)
        #u_numerical, info = cg(A, f)
        u_exact=exact_solution(m)
        L2_error_array[n - 3] = L_2_norm(m, u_numerical - u_exact)
        L2_relative_error[n - 3] = L2_error_array[n - 3] / L_2_norm(m, u_exact)
        L_infinity_error_array[n - 3] = L_infinity_norm(m, u_numerical - u_exact)
        L_infinity_relative_error_array[n - 3] = L_infinity_error_array[n - 3] / L_infinity_norm(m, u_exact)
        end_time = time.time()
        elapsed_time = end_time - start_time
        time_array = np.append(time_array, elapsed_time)
    print(f'L2_relative_error:{L2_relative_error}')
    print(f'L_infinity_error:{L_infinity_relative_error_array}')
    print(f'program running time:{time_array}')
    log_h_array = np.log(h_array)
    log_L2_relative_error = np.log(L2_relative_error)
    log_L_infinity_relative_error = np.log(L_infinity_relative_error_array)
    plt.plot(log_h_array, log_L2_relative_error, label=f'(log_L2_error)-(log_h)')
    # 添加标签和标题
    plt.xlabel('$\log(h)$', fontsize=12)
    plt.ylabel('$\log(E)$', fontsize=12)
    plt.title('Log-Log Plot of L2 Error Convergence', fontsize=14)
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.show()
    plt.plot(log_h_array, log_L_infinity_relative_error, label=f'(log_L_infinity_error)-(log_h)')
    # 添加标签和标题
    plt.xlabel('$\log(h)$', fontsize=12)
    plt.ylabel('$\log(E)$', fontsize=12)
    plt.title('Log-Log Plot of L_infinity Error Convergence', fontsize=14)
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.show()


























