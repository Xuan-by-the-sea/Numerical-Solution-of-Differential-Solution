import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import dblquad
from scipy.optimize import minimize_scalar
import math
import time

'''"This is the final version of the 2D finite element program."'''
'''u=sin(pi*x)sin(pi*y)exp(-x-y)'''

class Auxiliary_methods:
    '''A collection of auxiliary methods.Nx,Ny are the numbers of meshes in x,y axes'''
    Nx=16
    Ny=16
    h=1.0/Nx
    area=1.0/2*np.power(h,2)

    @staticmethod
    def getpoint(i):
        '''i[0],i[1] are the indices of points, in this function, we
        return the coordinate of the point whose index are[i[0],i[1]]'''
        coordinate=np.array([i[0]*Auxiliary_methods.h,i[1]*Auxiliary_methods.h])
        return coordinate

    @staticmethod
    def getpoint_P2(i):
        coordinate=np.array([i[0]*Auxiliary_methods.h/2,i[1]*Auxiliary_methods.h/2])
        return coordinate


    @staticmethod
    def global_index(i):
        '''global_index range from 0,1......(Nx+1)*(Ny+1)-1'''
        return int(i[0]*(Auxiliary_methods.Ny+1)+i[1])

    @staticmethod
    def global_index_P2(i):
        '''For P2 finite element,global_index rang from 0,1,......2(Nx+1)(Ny+1)-1'''
        return int(i[0]*(2*Auxiliary_methods.Ny+1)+i[1])

    @staticmethod
    def P1_element_basis_function(x, y, coordinate_j, coordinate_k):
        '''Basis functions in P1 finite element in the positive triangle'''
        phi_ = (((coordinate_j[0] * coordinate_k[1] - coordinate_k[0] * coordinate_j[1]) +
                (coordinate_j[1] - coordinate_k[1]) * x + (coordinate_k[0] - coordinate_j[0]) * y)
                / (2.0 * Auxiliary_methods.area))
        phi_=np.fabs(phi_)
        return phi_


    '''Basis functions in P2 finite element in the positive triangle.'''
    @staticmethod
    def P2_element_pos_i_basis(x,y,coordinate_i):
        phi_=((1.0-(x-coordinate_i[0])/Auxiliary_methods.h-(y-coordinate_i[1])/Auxiliary_methods.h)*
              (1.0-2.0*(x-coordinate_i[0])/Auxiliary_methods.h-2.0*(y-coordinate_i[1])/Auxiliary_methods.h))
        return phi_

    @staticmethod
    def P2_element_pos_j_basis(x,y,coordinate_i):
        phi_=(2.0*np.power(y-coordinate_i[1],2)/np.power(Auxiliary_methods.h,2)-
              (y-coordinate_i[1])/Auxiliary_methods.h)
        return phi_

    @staticmethod
    def P2_element_pos_k_basis(x,y,coordinate_i):
        phi_=(2.0*np.power(x-coordinate_i[0],2)/np.power(Auxiliary_methods.h,2)-
              (x-coordinate_i[0])/Auxiliary_methods.h)
        return phi_

    @staticmethod
    def P2_element_pos_ij_basis(x,y,coordiante_i):
        phi_=(4.0*(1.0-(x-coordiante_i[0])/Auxiliary_methods.h-(y-coordiante_i[1])/Auxiliary_methods.h)
              *(y-coordiante_i[1])/Auxiliary_methods.h)
        return phi_

    @staticmethod
    def P2_element_pos_jk_basis(x,y,coordinate_i):
        phi_=4.0*(x-coordinate_i[0])*(y-coordinate_i[1])/np.power(Auxiliary_methods.h,2)
        return phi_

    @staticmethod
    def P2_element_pos_ki_basis(x,y,coordinate_i):
        phi_=(4.0*(x-coordinate_i[0])/Auxiliary_methods.h*
              (1.0-(x-coordinate_i[0])/Auxiliary_methods.h-(y-coordinate_i[1])/Auxiliary_methods.h))
        return phi_


    '''Basis functions in P2 finite element in the inverted triangle.'''
    @staticmethod
    def P2_element_inv_i_basis(x,y,coordinate_i):
        phi_ = ((1.0 + (x - coordinate_i[0]) / Auxiliary_methods.h +
                 (y - coordinate_i[1]) / Auxiliary_methods.h) *
                (1.0 + 2.0 * (x - coordinate_i[0]) / Auxiliary_methods.h +
                 2.0 * (y - coordinate_i[1]) / Auxiliary_methods.h))
        return phi_
    @staticmethod
    def P2_element_inv_j_basis(x,y,coordinate_i):
        phi_=(2.0*np.power(y-coordinate_i[1],2)/np.power(Auxiliary_methods.h,2)+
              (y-coordinate_i[1])/Auxiliary_methods.h)
        return phi_

    @staticmethod
    def P2_element_inv_k_basis(x,y, coordinate_i):
        phi_ = (2.0 * np.power(x - coordinate_i[0], 2) / np.power(Auxiliary_methods.h, 2)
                + (x - coordinate_i[0]) /Auxiliary_methods.h)
        return phi_


    @staticmethod
    def P2_element_inv_ij_basis(x,y,coordinate_i):
        phi_=(4.0*(1.0-(coordinate_i[0]-x)/Auxiliary_methods.h-(coordinate_i[1]-y)/Auxiliary_methods.h)
              *(coordinate_i[1]-y)/Auxiliary_methods.h)
        return phi_

    @staticmethod
    def P2_element_inv_jk_basis(x,y,coordinate_i):
        phi_=4.0*(coordinate_i[0]-x)*(coordinate_i[1]-y)/np.power(Auxiliary_methods.h,2)
        return phi_

    @staticmethod
    def P2_element_inv_ki_basis(x,y,coordinate_i):
        phi_=(4.0*(coordinate_i[0]-x)/Auxiliary_methods.h*
              (1.0-(coordinate_i[0]-x)/Auxiliary_methods.h-(coordinate_i[1]-y)/Auxiliary_methods.h))
        return phi_

    @staticmethod
    def graP1_element_basis_function(x,y,coordinate_j,coordinate_k,coordinate_i):
        graphi_x=(coordinate_j[1]-coordinate_k[1])/(2.0*Auxiliary_methods.area)
        graphi_y=(coordinate_k[0]-coordinate_j[0])/(2.0*Auxiliary_methods.area)
        '''Here, the goal is to determine whether the points i,j,k are arranged in clockwise (CW) or counter-clockwise (CCW)
         order, thereby obtaining the sign of the gradient.'''
        phi_ = (((coordinate_j[0] * coordinate_k[1] - coordinate_k[0] * coordinate_j[1]) +
                 (coordinate_j[1] - coordinate_k[1]) * coordinate_i[0] + (coordinate_k[0] - coordinate_j[0]) * coordinate_i[1])
                / (2.0 * Auxiliary_methods.area))

        if phi_<0:
            graphi_x=-graphi_x
            graphi_y=-graphi_y

        return [graphi_x,graphi_y]
    @staticmethod
    def graP2_element_basis_pos_i(x,y,coordinate_i):
        graphi_x=(4.0/(Auxiliary_methods.h**2))*(x+y-coordinate_i[0]-coordinate_i[1])-3.0/Auxiliary_methods.h
        graphi_y=(4.0/(Auxiliary_methods.h**2))*(x+y-coordinate_i[0]-coordinate_i[1])-3.0/Auxiliary_methods.h
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_pos_j(y,coordinate_i):
        graphi_x=np.array(0.0)
        graphi_y=(4.0/(Auxiliary_methods.h**2))*(y-coordinate_i[1])-1.0/Auxiliary_methods.h
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_pos_k(x,coordinate_i):
        graphi_x=(4.0/(Auxiliary_methods.h**2))*(x-coordinate_i[0])-1.0/Auxiliary_methods.h
        graphi_y=np.array(0.0)
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_pos_ij(x,y,coordinate_i):
        graphi_x=-4.0/np.power(Auxiliary_methods.h,2)*(y-coordinate_i[1])
        graphi_y=(4.0/Auxiliary_methods.h*(1.0-(x-coordinate_i[0])/Auxiliary_methods.h)-
                  8.0*(y-coordinate_i[1])/np.power(Auxiliary_methods.h,2))
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_pos_jk(x,y,coordinate_i):
        graphi_x=4.0/np.power(Auxiliary_methods.h,2)*(y-coordinate_i[1])
        graphi_y=4.0/np.power(Auxiliary_methods.h,2)*(x-coordinate_i[0])
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_pos_ki(x,y,coordinate_i):
        graphi_x=(4.0/Auxiliary_methods.h*(1.0-(y-coordinate_i[1])/Auxiliary_methods.h)-
                  8.0*(x-coordinate_i[0])/np.power(Auxiliary_methods.h,2))
        graphi_y=-4.0/np.power(Auxiliary_methods.h,2)*(x-coordinate_i[0])
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_inv_i(x,y,coordinate_i):
        graphi_x=(4.0/(Auxiliary_methods.h**2))*(x+y-coordinate_i[0]-coordinate_i[1])+3.0/Auxiliary_methods.h
        graphi_y=(4.0/(Auxiliary_methods.h**2))*(x+y-coordinate_i[0]-coordinate_i[1])+3.0/Auxiliary_methods.h
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_inv_j(y,coordinate_i):
        graphi_x=np.array(0.0)
        graphi_y=(4.0/(Auxiliary_methods.h**2))*(y-coordinate_i[1])+1.0/Auxiliary_methods.h
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_inv_k(x,coordinate_i):
        graphi_x=(4.0/(Auxiliary_methods.h**2))*(x-coordinate_i[0])+1.0/Auxiliary_methods.h
        graphi_y=np.array(0.0)
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_inv_ij(x,y,coordinate_i):
        graphi_x=4.0*(coordinate_i[1]-y)/np.power(Auxiliary_methods.h,2)
        graphi_y=(8.0*(coordinate_i[1]-y)/np.power(Auxiliary_methods.h,2)-
                  4.0/Auxiliary_methods.h*(1.0-(coordinate_i[0]-x)/Auxiliary_methods.h))
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_inv_jk(x,y,coordinate_i):
        graphi_x=-4.0*(coordinate_i[1]-y)/np.power(Auxiliary_methods.h,2)
        graphi_y=-4.0*(coordinate_i[0]-x)/np.power(Auxiliary_methods.h,2)
        return [graphi_x,graphi_y]

    @staticmethod
    def graP2_element_basis_inv_ki(x,y,coordinate_i):
        graphi_x=(8.0*(coordinate_i[0]-x)/np.power(Auxiliary_methods.h,2)-
                  4.0/Auxiliary_methods.h*(1.0-(coordinate_i[1]-y)/Auxiliary_methods.h))
        graphi_y=4.0*(coordinate_i[0]-x)/np.power(Auxiliary_methods.h,2)
        return [graphi_x,graphi_y]

    '''depend on specific functions'''
    @staticmethod
    def u_exa_sol(x,y):
        result=np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)
        return result

    '''depend on specific functions'''
    @staticmethod
    def u_exa_der(x,y):
        u_x = np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)-np.exp(-x-y)*np.sin(np.pi*x)*np.sin(np.pi*y)
        u_y = np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)*np.exp(-x-y)-np.exp(-x-y)*np.sin(np.pi*x)*np.sin(np.pi*y)
        return [u_x,u_y]

    '''depend on specific functions'''
    @staticmethod
    def u_exa_L2_norm():
        integrand=lambda x,y:np.power(Auxiliary_methods.u_exa_sol(x,y),2)
        L2_norm,error=dblquad(integrand,0,1,0,1)
        L2_norm=np.sqrt(L2_norm)
        return L2_norm

    '''depend on specific functions'''
    @staticmethod
    def u_exa_L_infinity_norm():
        x_max=math.atan(np.pi)/np.pi
        y_max=math.atan(np.pi)/np.pi
        L_infinity = Auxiliary_methods.u_exa_sol(x_max,y_max)
        return L_infinity



    @staticmethod
    def u_num_sol(x,y,coe,category):
        '''category=P1 or P2'''
        '''Firstly, determine in which triangular element the point lies.'''
        index_i=np.zeros(2)
        index_i[0]=int((x-x%Auxiliary_methods.h)/Auxiliary_methods.h)
        index_i[1]=int((y-y%Auxiliary_methods.h)/Auxiliary_methods.h)
        judgment=x-index_i[0]*Auxiliary_methods.h+y-index_i[1]*Auxiliary_methods.h
        num_sol=0.0
        if judgment<=Auxiliary_methods.h:
            coordinate_i = [index_i[0] * Auxiliary_methods.h, index_i[1] * Auxiliary_methods.h]
            coordinate_j = [index_i[0] * Auxiliary_methods.h, (index_i[1] + 1) * Auxiliary_methods.h]
            coordinate_k = [(index_i[0] + 1) * Auxiliary_methods.h, index_i[1] * Auxiliary_methods.h]
            if category=="P1":
                global_i = Auxiliary_methods.global_index([index_i[0], index_i[1]])
                global_j = Auxiliary_methods.global_index([index_i[0], index_i[1] + 1])
                global_k = Auxiliary_methods.global_index([index_i[0] + 1, index_i[1]])
                num_sol=(coe[global_i]*Auxiliary_methods.P1_element_basis_function(x,y,coordinate_j,coordinate_k)+
                         coe[global_j]*Auxiliary_methods.P1_element_basis_function(x,y,coordinate_k,coordinate_i)+
                         coe[global_k]*Auxiliary_methods.P1_element_basis_function(x,y,coordinate_i,coordinate_j))
            if category=="P2":
                index_i[0]=2*index_i[0]
                index_i[1]=2*index_i[1]
                global_i = Auxiliary_methods.global_index_P2(index_i)
                global_j = Auxiliary_methods.global_index_P2([index_i[0], index_i[1] + 2])
                global_k = Auxiliary_methods.global_index_P2([index_i[0] + 2, index_i[1]])
                global_ij=Auxiliary_methods.global_index_P2([index_i[0],index_i[1]+1])
                global_jk=Auxiliary_methods.global_index_P2([index_i[0]+1,index_i[1]+1])
                global_ki=Auxiliary_methods.global_index_P2([index_i[0]+1,index_i[1]])
                num_sol=(coe[global_i]*Auxiliary_methods.P2_element_pos_i_basis(x,y,coordinate_i)+
                         coe[global_j]*Auxiliary_methods.P2_element_pos_j_basis(x,y,coordinate_i)+
                         coe[global_k]*Auxiliary_methods.P2_element_pos_k_basis(x,y,coordinate_i)+
                         coe[global_ij]*Auxiliary_methods.P2_element_pos_ij_basis(x,y,coordinate_i)+
                         coe[global_jk]*Auxiliary_methods.P2_element_pos_jk_basis(x,y,coordinate_i)+
                         coe[global_ki]*Auxiliary_methods.P2_element_pos_ki_basis(x,y,coordinate_i))
        else:
            coordinate_i=[(index_i[0]+1)*Auxiliary_methods.h,(index_i[1]+1)*Auxiliary_methods.h]
            coordinate_j=[(index_i[0]+1)*Auxiliary_methods.h,index_i[1]*Auxiliary_methods.h]
            coordinate_k=[index_i[0]*Auxiliary_methods.h,(index_i[1]+1)*Auxiliary_methods.h]
            if category=="P1":
                global_i = Auxiliary_methods.global_index([index_i[0] + 1, index_i[1] + 1])
                global_j = Auxiliary_methods.global_index([index_i[0] + 1, index_i[1]])
                global_k = Auxiliary_methods.global_index([index_i[0], index_i[1] + 1])
                num_sol=(coe[global_i]*Auxiliary_methods.P1_element_basis_function(x,y,coordinate_j,coordinate_k)+
                         coe[global_j]*Auxiliary_methods.P1_element_basis_function(x,y,coordinate_k,coordinate_i)+
                         coe[global_k]*Auxiliary_methods.P1_element_basis_function(x,y,coordinate_i,coordinate_j))
            if category=="P2":
                index_i[0] = 2 * index_i[0]+2
                index_i[1] = 2 * index_i[1]+2
                global_i = Auxiliary_methods.global_index_P2(index_i)
                global_j = Auxiliary_methods.global_index_P2([index_i[0], index_i[1] - 2])
                global_k = Auxiliary_methods.global_index_P2([index_i[0] - 2, index_i[1]])
                global_ij = Auxiliary_methods.global_index_P2([index_i[0], index_i[1] - 1])
                global_jk = Auxiliary_methods.global_index_P2([index_i[0] - 1, index_i[1] - 1])
                global_ki = Auxiliary_methods.global_index_P2([index_i[0] - 1, index_i[1]])
                num_sol=(coe[global_i]*Auxiliary_methods.P2_element_inv_i_basis(x,y,coordinate_i)+
                         coe[global_j]*Auxiliary_methods.P2_element_inv_j_basis(x,y,coordinate_i)+
                         coe[global_k]*Auxiliary_methods.P2_element_inv_k_basis(x,y,coordinate_i)+
                         coe[global_ij]*Auxiliary_methods.P2_element_inv_ij_basis(x,y,coordinate_i)+
                         coe[global_jk]*Auxiliary_methods.P2_element_inv_jk_basis(x,y,coordinate_i)+
                         coe[global_ki]*Auxiliary_methods.P2_element_inv_ki_basis(x,y,coordinate_i))
        return num_sol
    @staticmethod
    def L2_relative_error(coe,category):
        L2_error=0.0
        for i in np.arange(Auxiliary_methods.Nx):
            for j in np.arange(Auxiliary_methods.Ny):
                '''Note that i, j represents the top-left corner vertex of each square.'''
                coordinate=Auxiliary_methods.getpoint([i,j])
                L2_error+=((Auxiliary_methods.u_num_sol(coordinate[0],coordinate[1],coe,category)-
                          Auxiliary_methods.u_exa_sol(coordinate[0],coordinate[1]))**2)*(Auxiliary_methods.h**2)
        u_exa_L2=Auxiliary_methods.u_exa_L2_norm()
        relative_error=np.sqrt(L2_error)/u_exa_L2
        return relative_error

    @staticmethod
    def L_infinity_relative_error(coe,category):
        L_infinity_error=0.0
        for i in np.arange(Auxiliary_methods.Nx):
            for j in np.arange(Auxiliary_methods.Ny):
                '''Note that i, j represents the top-left corner vertex of each square.'''
                coordinate=Auxiliary_methods.getpoint([i,j])
                error=np.fabs(Auxiliary_methods.u_num_sol(coordinate[0],coordinate[1],coe,category)-
                       Auxiliary_methods.u_exa_sol(coordinate[0],coordinate[1]))
                if error>L_infinity_error:
                    L_infinity_error=error
        u_exa_L_infinity=Auxiliary_methods.u_exa_L_infinity_norm()
        relative_error=L_infinity_error/u_exa_L_infinity
        return relative_error





class TriangleFEM:

    def __init__(self,i,j,k,Nx,Ny,type,lambda_,miu_):
        self.i=i
        self.j=j
        self.k=k
        self.Nx=Nx
        self.Ny=Ny
        self.type=type
        self.h=(1.0/Nx)
        self.area=1.0/2*Auxiliary_methods.h*Auxiliary_methods.h
        self.lambda_=lambda_
        self.miu_=miu_

    @property
    def p1(self):
        return Auxiliary_methods.getpoint(self.i)

    @property
    def p2(self):
        return Auxiliary_methods.getpoint(self.j)

    @property
    def p3(self):
        return Auxiliary_methods.getpoint(self.k)








    '''force term,depend on specific functions'''
    def force_function(self,x,y):
        '''(λ + 3μ)π2 sin πx sin πy − (λ + μ)π2 cos πx cos πy'''
        f=-((self.lambda_+2.0*self.miu_)*((1.0-np.pi**2)*np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)-2.0*np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y))+
            self.miu_*((1.0-np.pi**2)*np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)-2.0*np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)*np.exp(-x-y))+
            (self.lambda_+self.miu_)*((np.pi**2)*np.cos(np.pi*x)*np.cos(np.pi*y)*np.exp(-x-y)-np.pi*np.cos(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)-
                                      np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)*np.exp(-x-y)+np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-x-y)))
        return f

    '''coefficient functions,depend on specific functions'''
    def a_11(self,x,y):
        a_11=self.lambda_+2.0*self.miu_
        return a_11

    def a_12(self,x,y):
        a_12=(self.lambda_+self.miu_)/2
        return a_12

    def a_21(self,x,y):
        a_21=(self.lambda_+self.miu_)/2
        return a_21

    def a_22(self,x,y):
        a_22=self.miu_
        return a_22


    '''    def P1_element_basis_pos_function(self,x,y,coordinate_j,coordinate_k):
        phi_=((coordinate_j[0]*coordinate_k[1]-coordinate_k[0]*coordinate_j[1])+
              (coordinate_j[1]-coordinate_k[1])*x+(coordinate_k[0]-coordinate_j[0])*y)/(2.0*self.area)
        return phi_'''
    def P1_element_sti_function_ij(self,x,y,coordinate_i,coordinate_j,coordinate_k):
        '''This is the integral function corresponding to the coefficient
        aij(i!=j) when solving the coefficient matrix A, in P1 element situation'''
        graphi_i_x,graphi_i_y=Auxiliary_methods.graP1_element_basis_function(x,y,coordinate_j,coordinate_k,coordinate_i)
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP1_element_basis_function(x,y,coordinate_k,coordinate_i,coordinate_j)
        aij=(self.a_11(x,y)*graphi_i_x*graphi_j_x+self.a_12(x,y)*graphi_i_x*graphi_j_y
             +self.a_21(x,y)*graphi_i_y*graphi_j_x+self.a_22(x,y)*graphi_i_y*graphi_j_y)
        return aij



    def P1_element_sti_function_ii(self,x,y,coordinate_j,coordinate_k,coordinate_i):
        '''This is the integral function corresponding to the coefficient
                aij(i==j) when solving the coefficient matrix A, in P1 element situation'''
        graphi_i_x, graphi_i_y = Auxiliary_methods.graP1_element_basis_function(x, y, coordinate_j, coordinate_k,coordinate_i)
        aii=(self.a_11(x,y)*graphi_i_x*graphi_i_x+self.a_12(x,y)*graphi_i_x*graphi_i_y
             +self.a_21(x,y)*graphi_i_y*graphi_i_x+self.a_22(x,y)*graphi_i_y*graphi_i_y)
        return aii

    '''This is the function expressions of the integral functions corresponding to the coefficient aij 
            in the P2 finite element positive triangle case, with the numbering i at the bottom-left vertex, 
            and ijk sorted counterclockwise.Due to the form of the gradient, ajk is equal to 0'''
    def P2_element_sti_function_pos_ii(self,x,y,coordinate_i):
        graphi_x,graphi_y=Auxiliary_methods.graP2_element_basis_pos_i(x,y,coordinate_i)
        a_pos_ii=(self.a_11(x,y)*graphi_x*graphi_x+self.a_12(x,y)*graphi_x*graphi_y
                  +self.a_21(x,y)*graphi_y*graphi_x+self.a_22(x,y)*graphi_y*graphi_y)
        return a_pos_ii

    def P2_element_sti_function_pos_ij(self,x,y,coordinate_i):
        graphi_i_x,graphi_i_y=Auxiliary_methods.graP2_element_basis_pos_i(x,y,coordinate_i)
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_pos_j(y,coordinate_i)
        a_pos_ij=(self.a_11(x,y)*graphi_i_x*graphi_j_x+self.a_12(x,y)*graphi_i_x*graphi_j_y
                  +self.a_21(x,y)*graphi_i_y*graphi_j_x+self.a_22(x,y)*graphi_i_y*graphi_j_y)
        return a_pos_ij

    def P2_element_sti_function_pos_ik(self, x, y, coordinate_i):
        graphi_i_x,graphi_i_y=Auxiliary_methods.graP2_element_basis_pos_i(x,y,coordinate_i)
        graphi_k_x,graphi_k_y=Auxiliary_methods.graP2_element_basis_pos_k(x,coordinate_i)
        a_pos_ik=(self.a_11(x,y)*graphi_i_x*graphi_k_x+self.a_12(x,y)*graphi_i_x*graphi_k_y
                  +self.a_21(x,y)*graphi_i_y*graphi_k_x+self.a_22(x,y)*graphi_i_y*graphi_k_y)
        return a_pos_ik

    def P2_element_sti_function_pos_i_ij(self,x,y,coordinate_i):
        graphi_i_x,graphi_i_y=Auxiliary_methods.graP2_element_basis_pos_i(x,y,coordinate_i)
        graphi_ij_x,graphi_ij_y=Auxiliary_methods.graP2_element_basis_pos_ij(x,y,coordinate_i)
        a_pos_i_ij=(self.a_11(x,y)*graphi_i_x*graphi_ij_x+self.a_12(x,y)*graphi_i_x*graphi_ij_y+
                    self.a_21(x,y)*graphi_i_y*graphi_ij_x+self.a_22(x,y)*graphi_i_y*graphi_ij_y)
        return a_pos_i_ij

    def P2_element_sti_function_pos_i_jk(self,x,y,coordinate_i):
        graphi_i_x, graphi_i_y = Auxiliary_methods.graP2_element_basis_pos_i(x, y, coordinate_i)
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_pos_jk(x,y,coordinate_i)
        a_pos_i_jk=(self.a_11(x,y)*graphi_i_x*graphi_jk_x+self.a_12(x,y)*graphi_i_x*graphi_jk_y+
                    self.a_21(x,y)*graphi_i_y*graphi_jk_x+self.a_22(x,y)*graphi_i_y*graphi_jk_y)
        return a_pos_i_jk

    def P2_element_sti_function_pos_i_ki(self,x,y,coordinate_i):
        graphi_i_x, graphi_i_y = Auxiliary_methods.graP2_element_basis_pos_i(x, y, coordinate_i)
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_pos_ki(x,y,coordinate_i)
        a_pos_i_ki=(self.a_11(x,y)*graphi_i_x*graphi_ki_x+self.a_12(x,y)*graphi_i_x*graphi_ki_y+
                    self.a_21(x,y)*graphi_i_y*graphi_ki_x+self.a_22(x,y)*graphi_i_y*graphi_ki_y)
        return a_pos_i_ki


    def P2_element_sti_function_pos_jj(self, x, y, coordinate_i):
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_pos_j(y,coordinate_i)
        a_pos_jj=(self.a_11(x,y)*graphi_j_x*graphi_j_x+self.a_12(x,y)*graphi_j_x*graphi_j_y+
                  self.a_21(x,y)*graphi_j_y*graphi_j_x+self.a_22(x,y)*graphi_j_y*graphi_j_y)
        return a_pos_jj

    def P2_element_sti_function_pos_j_ij(self,x,y,coordinate_i):
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_pos_j(y,coordinate_i)
        graphi_ij_x,graphi_ij_y=Auxiliary_methods.graP2_element_basis_pos_ij(x,y,coordinate_i)
        a_pos_j_ij=(self.a_11(x,y)*graphi_j_x*graphi_ij_x+self.a_12(x,y)*graphi_j_x*graphi_ij_y+
                    self.a_21(x,y)*graphi_j_y*graphi_ij_x+self.a_22(x,y)*graphi_j_y*graphi_ij_y)
        return a_pos_j_ij

    def P2_element_sti_function_pos_j_jk(self,x,y,coordinate_i):
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_pos_j(y,coordinate_i)
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_pos_jk(x,y,coordinate_i)
        a_pos_j_jk=(self.a_11(x,y)*graphi_j_x*graphi_jk_x+self.a_12(x,y)*graphi_j_x*graphi_jk_y+
                    self.a_21(x,y)*graphi_j_y*graphi_jk_x+self.a_22(x,y)*graphi_j_y*graphi_jk_y)
        return a_pos_j_jk

    def P2_element_sti_function_pos_j_ki(self,x,y,coordinate_i):
        graphi_j_x, graphi_j_y = Auxiliary_methods.graP2_element_basis_pos_j(y, coordinate_i)
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_pos_ki(x,y,coordinate_i)
        a_pos_j_ki=(self.a_11(x,y)*graphi_j_x*graphi_ki_x+self.a_12(x,y)*graphi_j_x*graphi_ki_y
                    +self.a_21(x,y)*graphi_j_y*graphi_ki_x+self.a_22(x,y)*graphi_j_y*graphi_ki_y)
        return a_pos_j_ki
    def P2_element_sti_function_pos_kk(self, x, y, coordinate_i):
        graphi_k_x,graphi_k_y=Auxiliary_methods.graP2_element_basis_pos_k(x,coordinate_i)
        a_pos_kk = (self.a_11(x,y)*graphi_k_x * graphi_k_x + self.a_12(x,y)*graphi_k_x*graphi_k_y
                    +self.a_21(x,y)*graphi_k_y*graphi_k_x+self.a_22(x,y)*graphi_k_y * graphi_k_y)
        return a_pos_kk

    def P2_element_sti_function_pos_k_ij(self,x,y,coordinate_i):
        graphi_k_x, graphi_k_y = Auxiliary_methods.graP2_element_basis_pos_k(x, coordinate_i)
        graphi_ij_x, graphi_ij_y = Auxiliary_methods.graP2_element_basis_pos_ij(x, y, coordinate_i)
        a_pos_k_ij=(self.a_11(x,y)*graphi_k_x*graphi_ij_x+self.a_12(x,y)*graphi_k_x*graphi_ij_y
                    +self.a_21(x,y)*graphi_k_y*graphi_ij_x+self.a_22(x,y)*graphi_k_y*graphi_ij_y)
        return a_pos_k_ij

    def P2_element_sti_function_pos_k_jk(self,x,y,coordinate_i):
        graphi_k_x,graphi_k_y=Auxiliary_methods.graP2_element_basis_pos_k(x,coordinate_i)
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_pos_jk(x,y,coordinate_i)
        a_pos_k_jk=(self.a_11(x,y)*graphi_k_x*graphi_jk_x+self.a_12(x,y)*graphi_k_x*graphi_jk_y
                    +self.a_21(x,y)*graphi_k_y*graphi_jk_x+self.a_22(x,y)*graphi_k_y*graphi_jk_y)
        return a_pos_k_jk


    def P2_element_sti_function_pos_k_ki(self,x,y,coordinate_i):
        graphi_k_x,graphi_k_y=Auxiliary_methods.graP2_element_basis_pos_k(x,coordinate_i)
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_pos_ki(x,y,coordinate_i)
        a_pos_k_ki=(self.a_11(x,y)*graphi_k_x*graphi_ki_x+self.a_12(x,y)*graphi_k_x*graphi_ki_y
                    +self.a_21(x,y)*graphi_k_y*graphi_ki_x+self.a_22(x,y)*graphi_k_y*graphi_ki_y)
        return a_pos_k_ki

    def P2_element_sti_function_pos_ij_ij(self,x,y,coordinate):
        graphi_ij_x,graphi_ij_y=Auxiliary_methods.graP2_element_basis_pos_ij(x,y,coordinate)
        a_pos_ij_ij=(self.a_11(x,y)*graphi_ij_x*graphi_ij_x+self.a_12(x,y)*graphi_ij_x*graphi_ij_y
                     +self.a_21(x,y)*graphi_ij_x*graphi_ij_y+self.a_22(x,y)*graphi_ij_y*graphi_ij_y)
        return a_pos_ij_ij

    def P2_element_sti_function_pos_ij_jk(self,x,y,coordinate):
        graphi_ij_x,graphi_ij_y=Auxiliary_methods.graP2_element_basis_pos_ij(x,y,coordinate)
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_pos_jk(x,y,coordinate)
        a_pos_ij_jk=(self.a_11(x,y)*graphi_ij_x*graphi_jk_x+self.a_12(x,y)*graphi_ij_x*graphi_jk_y
                     +self.a_21(x,y)*graphi_ij_y*graphi_jk_x+self.a_22(x,y)*graphi_ij_y*graphi_jk_y)
        return a_pos_ij_jk

    def P2_element_sti_function_pos_ij_ki(self,x,y,coordinate):
        graphi_ij_x,graphi_ij_y=Auxiliary_methods.graP2_element_basis_pos_ij(x,y,coordinate)
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_pos_ki(x,y,coordinate)
        a_pos_ij_ki=(self.a_11(x,y)*graphi_ij_x*graphi_ki_x+self.a_12(x,y)*graphi_ij_x*graphi_ki_y
                     +self.a_21(x,y)*graphi_ij_y*graphi_ki_x+self.a_22(x,y)*graphi_ij_y*graphi_ki_y)
        return a_pos_ij_ki

    def P2_element_sti_function_pos_jk_jk(self,x,y,coordinate):
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_pos_jk(x,y,coordinate)
        a_pos_jk_jk=(self.a_11(x,y)*graphi_jk_x*graphi_jk_x+self.a_12(x,y)*graphi_jk_x*graphi_jk_y
                     +self.a_21(x,y)*graphi_jk_y*graphi_jk_x+self.a_22(x,y)*graphi_jk_y*graphi_jk_y)
        return a_pos_jk_jk

    def P2_element_sti_function_pos_jk_ki(self,x,y,coordinate):
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_pos_jk(x,y,coordinate)
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_pos_ki(x,y,coordinate)
        a_pos_jk_ki=(self.a_11(x,y)*graphi_jk_x*graphi_ki_x+self.a_12(x,y)*graphi_jk_x*graphi_ki_y
                     +self.a_21(x,y)*graphi_jk_y*graphi_ki_x+self.a_22(x,y)*graphi_jk_y*graphi_ki_y)
        return a_pos_jk_ki

    def P2_element_sti_function_pos_ki_ki(self,x,y,coordinate):
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_pos_ki(x,y,coordinate)
        a_pos_ki_ki=(self.a_11(x,y)*graphi_ki_x*graphi_ki_x+self.a_12(x,y)*graphi_ki_x*graphi_ki_y
                     +self.a_21(x,y)*graphi_ki_y*graphi_ki_x+self.a_22(x,y)*graphi_ki_y*graphi_ki_y)
        return a_pos_ki_ki

    '''This is the function expressions of the integral functions corresponding to the coefficient aij 
                in the P2 finite element inverted triangle case, with the numbering i at the upper-right vertex, 
                and ijk sorted counterclockwise.Due to the form of the gradient, ajk is equal to 0'''
    def P2_element_sti_function_inv_ii(self,x,y,coordinate_i):
        graphi_i_x,graphi_i_y=Auxiliary_methods.graP2_element_basis_inv_i(x,y,coordinate_i)
        a_inv_ii=(self.a_11(x,y)*graphi_i_x*graphi_i_x+self.a_12(x,y)*graphi_i_x*graphi_i_y
                  +self.a_21(x,y)*graphi_i_y*graphi_i_x+self.a_22(x,y)*graphi_i_y*graphi_i_y)
        return a_inv_ii

    def P2_element_sti_function_inv_ij(self,x,y,coordinate_i):
        graphi_i_x,graphi_i_y=Auxiliary_methods.graP2_element_basis_inv_i(x,y,coordinate_i)
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_inv_j(y,coordinate_i)
        a_inv_ij=(self.a_11(x,y)*graphi_i_x*graphi_j_x+self.a_12(x,y)*graphi_i_x*graphi_j_y
                  +self.a_21(x,y)*graphi_i_y*graphi_j_x+self.a_22(x,y)*graphi_i_y*graphi_j_y)
        return a_inv_ij

    def P2_element_sti_function_inv_ik(self, x, y, coordinate_i):
        graphi_i_x, graphi_i_y = Auxiliary_methods.graP2_element_basis_inv_i(x, y, coordinate_i)
        graphi_k_x,graphi_k_y=Auxiliary_methods.graP2_element_basis_inv_k(x,coordinate_i)
        a_inv_ik=(self.a_11(x,y)*graphi_i_x*graphi_k_x+self.a_12(x,y)*graphi_i_x*graphi_k_y
                  +self.a_21(x,y)*graphi_i_y*graphi_k_x+self.a_22(x,y)*graphi_i_y*graphi_k_y)
        return a_inv_ik


    def P2_element_sti_function_inv_i_ij(self,x,y,coordinate_i):
        graphi_i_x,graphi_i_y=Auxiliary_methods.graP2_element_basis_inv_i(x,y,coordinate_i)
        graphi_ij_x,graphi_ij_y=Auxiliary_methods.graP2_element_basis_inv_ij(x,y,coordinate_i)
        a_inv_i_ij=(self.a_11(x,y)*graphi_i_x*graphi_ij_x+self.a_12(x,y)*graphi_i_x*graphi_ij_y
                    +self.a_21(x,y)*graphi_i_y*graphi_ij_x+self.a_22(x,y)*graphi_i_y*graphi_ij_y)
        return a_inv_i_ij

    def P2_element_sti_function_inv_i_jk(self,x,y,coordinate_i):
        graphi_i_x, graphi_i_y = Auxiliary_methods.graP2_element_basis_inv_i(x, y, coordinate_i)
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_inv_jk(x,y,coordinate_i)
        a_inv_i_jk=(self.a_11(x,y)*graphi_i_x*graphi_jk_x+self.a_12(x,y)*graphi_i_x*graphi_jk_y
                    +self.a_21(x,y)*graphi_i_y*graphi_jk_x+self.a_22(x,y)*graphi_i_y*graphi_jk_y)
        return a_inv_i_jk

    def P2_element_sti_function_inv_i_ki(self,x,y,coordinate_i):
        graphi_i_x, graphi_i_y = Auxiliary_methods.graP2_element_basis_inv_i(x, y, coordinate_i)
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_inv_ki(x,y,coordinate_i)
        a_inv_i_ki=(self.a_11(x,y)*graphi_i_x*graphi_ki_x+self.a_12(x,y)*graphi_i_x*graphi_ki_y
                    +self.a_21(x,y)*graphi_i_y*graphi_ki_x+self.a_22(x,y)*graphi_i_y*graphi_ki_y)
        return a_inv_i_ki

    def P2_element_sti_function_inv_jj(self, x, y, coordinate_i):
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_inv_j(y,coordinate_i)
        a_inv_jj=(self.a_11(x,y)*graphi_j_x*graphi_j_x+self.a_12(x,y)*graphi_j_x*graphi_j_y
                  +self.a_21(x,y)*graphi_j_y*graphi_j_x+self.a_22(x,y)*graphi_j_y*graphi_j_y)
        return a_inv_jj

    def P2_element_sti_function_inv_j_ij(self,x,y,coordinate_i):
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_inv_j(y,coordinate_i)
        graphi_ij_x,graphi_ij_y=Auxiliary_methods.graP2_element_basis_inv_ij(x,y,coordinate_i)
        a_inv_j_ij=(self.a_11(x,y)*graphi_j_x*graphi_ij_x+self.a_12(x,y)*graphi_j_x*graphi_ij_y
                    +self.a_21(x,y)*graphi_j_y*graphi_ij_x+self.a_22(x,y)*graphi_j_y*graphi_ij_y)
        return a_inv_j_ij

    def P2_element_sti_function_inv_j_jk(self,x,y,coordinate_i):
        graphi_j_x,graphi_j_y=Auxiliary_methods.graP2_element_basis_inv_j(y,coordinate_i)
        graphi_jk_x,graphi_jk_y=Auxiliary_methods.graP2_element_basis_inv_jk(x,y,coordinate_i)
        a_inv_j_jk=(self.a_11(x,y)*graphi_j_x*graphi_jk_x+self.a_12(x,y)*graphi_j_x*graphi_jk_y
                    +self.a_21(x,y)*graphi_j_y*graphi_jk_x+self.a_22(x,y)*graphi_j_y*graphi_jk_y)
        return a_inv_j_jk

    def P2_element_sti_function_inv_j_ki(self,x,y,coordinate_i):
        graphi_j_x, graphi_j_y = Auxiliary_methods.graP2_element_basis_inv_j(y, coordinate_i)
        graphi_ki_x,graphi_ki_y=Auxiliary_methods.graP2_element_basis_inv_ki(x,y,coordinate_i)
        a_inv_j_ki=(self.a_11(x,y)*graphi_j_x*graphi_ki_x+self.a_12(x,y)*graphi_j_x*graphi_ki_y
                    +self.a_21(x,y)*graphi_j_y*graphi_ki_x+self.a_22(x,y)*graphi_j_y*graphi_ki_y)
        return a_inv_j_ki

    def P2_element_sti_function_inv_kk(self, x, y, coordinate_i):
        graphi_k_x,graphi_k_y=Auxiliary_methods.graP2_element_basis_inv_k(x,coordinate_i)
        a_inv_kk=(self.a_11(x,y)*graphi_k_x*graphi_k_x+self.a_12(x,y)*graphi_k_x*graphi_k_y
                  +self.a_21(x,y)*graphi_k_y*graphi_k_x+self.a_22(x,y)*graphi_k_y*graphi_k_y)
        return a_inv_kk

    def P2_element_sti_function_inv_k_ij(self, x, y, coordinate_i):
        graphi_k_x, graphi_k_y = Auxiliary_methods.graP2_element_basis_inv_k(x, coordinate_i)
        graphi_ij_x, graphi_ij_y = Auxiliary_methods.graP2_element_basis_inv_ij(x, y, coordinate_i)
        a_inv_k_ij = (self.a_11(x,y)*graphi_k_x*graphi_ij_x+self.a_12(x,y)*graphi_k_x*graphi_ij_y
                      +self.a_21(x,y)*graphi_k_y*graphi_ij_x+self.a_22(x,y)*graphi_k_y*graphi_ij_y)
        return a_inv_k_ij

    def P2_element_sti_function_inv_k_jk(self, x, y, coordinate_i):
        graphi_k_x, graphi_k_y = Auxiliary_methods.graP2_element_basis_inv_k(x, coordinate_i)
        graphi_jk_x, graphi_jk_y = Auxiliary_methods.graP2_element_basis_inv_jk(x, y, coordinate_i)
        a_inv_k_jk = (self.a_11(x,y)*graphi_k_x*graphi_jk_x+self.a_12(x,y)*graphi_k_x*graphi_jk_y
                      +self.a_21(x,y)*graphi_k_y*graphi_jk_x+self.a_22(x,y)*graphi_k_y * graphi_jk_y)
        return a_inv_k_jk

    def P2_element_sti_function_inv_k_ki(self, x, y, coordinate_i):
        graphi_k_x, graphi_k_y = Auxiliary_methods.graP2_element_basis_inv_k(x, coordinate_i)
        graphi_ki_x, graphi_ki_y = Auxiliary_methods.graP2_element_basis_inv_ki(x, y, coordinate_i)
        a_inv_k_ki = (self.a_11(x,y)*graphi_k_x*graphi_ki_x+self.a_12(x,y)*graphi_k_x*graphi_ki_y
                      +self.a_21(x,y)*graphi_k_y*graphi_ki_x+self.a_22(x,y)*graphi_k_y*graphi_ki_y)
        return a_inv_k_ki

    def P2_element_sti_function_inv_ij_ij(self, x, y, coordinate):
        graphi_ij_x, graphi_ij_y = Auxiliary_methods.graP2_element_basis_inv_ij(x, y, coordinate)
        a_inv_ij_ij = (self.a_11(x,y)*graphi_ij_x*graphi_ij_x+self.a_12(x,y)*graphi_ij_x*graphi_ij_y
                       +self.a_21(x,y)*graphi_ij_y*graphi_ij_x+self.a_22(x,y)*graphi_ij_y*graphi_ij_y)
        return a_inv_ij_ij

    def P2_element_sti_function_inv_ij_jk(self, x, y, coordinate):
        graphi_ij_x, graphi_ij_y = Auxiliary_methods.graP2_element_basis_inv_ij(x, y, coordinate)
        graphi_jk_x, graphi_jk_y = Auxiliary_methods.graP2_element_basis_inv_jk(x, y, coordinate)
        a_inv_ij_jk = (self.a_11(x,y)*graphi_ij_x*graphi_jk_x+self.a_12(x,y)*graphi_ij_x*graphi_jk_y
                       +self.a_21(x,y)*graphi_ij_y*graphi_jk_x+self.a_22(x,y)*graphi_ij_y * graphi_jk_y)
        return a_inv_ij_jk

    def P2_element_sti_function_inv_ij_ki(self, x, y, coordinate):
        graphi_ij_x, graphi_ij_y = Auxiliary_methods.graP2_element_basis_inv_ij(x, y, coordinate)
        graphi_ki_x, graphi_ki_y = Auxiliary_methods.graP2_element_basis_inv_ki(x, y, coordinate)
        a_inv_ij_ki = (self.a_11(x,y)*graphi_ij_x*graphi_ki_x+self.a_12(x,y)*graphi_ij_x*graphi_ki_y
                       +self.a_21(x,y)*graphi_ij_y*graphi_ki_x+self.a_22(x,y)*graphi_ij_y*graphi_ki_y)
        return a_inv_ij_ki

    def P2_element_sti_function_inv_jk_jk(self, x, y, coordinate):
        graphi_jk_x, graphi_jk_y = Auxiliary_methods.graP2_element_basis_inv_jk(x, y, coordinate)
        a_inv_jk_jk = (self.a_11(x,y)*graphi_jk_x * graphi_jk_x +self.a_12(x,y)*graphi_jk_x*graphi_jk_y
                       +self.a_21(x,y)*graphi_jk_y*graphi_jk_x+ self.a_22(x,y)*graphi_jk_y * graphi_jk_y)
        return a_inv_jk_jk

    def P2_element_sti_function_inv_jk_ki(self, x, y, coordinate):
        graphi_jk_x, graphi_jk_y = Auxiliary_methods.graP2_element_basis_inv_jk(x, y, coordinate)
        graphi_ki_x, graphi_ki_y = Auxiliary_methods.graP2_element_basis_inv_ki(x, y, coordinate)
        a_inv_jk_ki = (self.a_11(x,y)*graphi_jk_x * graphi_ki_x +self.a_12(x,y)*graphi_jk_x*graphi_ki_y
                       +self.a_21(x,y)*graphi_jk_y*graphi_ki_x+ self.a_22(x,y)*graphi_jk_y * graphi_ki_y)
        return a_inv_jk_ki

    def P2_element_sti_function_inv_ki_ki(self, x, y, coordinate):
        graphi_ki_x, graphi_ki_y = Auxiliary_methods.graP2_element_basis_inv_ki(x, y, coordinate)
        a_inv_ki_ki = (self.a_11(x,y)*graphi_ki_x * graphi_ki_x +self.a_12(x,y)*graphi_ki_x*graphi_ki_y
                       +self.a_21(x,y)*graphi_ki_y*graphi_ki_x+ self.a_22(x,y)*graphi_ki_y * graphi_ki_y)
        return a_inv_ki_ki


    def Gauss_quadrature_P2(self,coordinate_i,f,category):
        quadrature=0.0
        if category=="P2_pos":
            weight_point_1 = [coordinate_i[0]+(1.0/3)*Auxiliary_methods.h,coordinate_i[1]+(1.0/3)*Auxiliary_methods.h]
            weight_point_2 = [coordinate_i[0]+((6.0+np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]+((6.0+np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_3 = [coordinate_i[0]+((9.0-2.0*np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]+((6.0+np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_4 = [coordinate_i[0]+((6.0+np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]+((9.0-2.0*np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_5 = [coordinate_i[0]+((6.0-np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]+((6.0-np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_6 = [coordinate_i[0]+((9.0+2.0*np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]+((6.0-np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_7 = [coordinate_i[0]+((6.0-np.sqrt(15))/21)* Auxiliary_methods.h,coordinate_i[1]+((9.0+2.0*np.sqrt(15))/21)*Auxiliary_methods.h]
            quadrature = (2.0 * self.area * (9 / 80 * f(weight_point_1[0], weight_point_1[1], coordinate_i) +
                        ((155.0 + np.sqrt(15)) / 2400) *(f(weight_point_2[0], weight_point_2[1], coordinate_i) +
                        f(weight_point_3[0], weight_point_3[1], coordinate_i)+
                        f(weight_point_4[0], weight_point_4[1], coordinate_i)) + ((155.0 - np.sqrt(15)) / 2400) *
                          (f(weight_point_5[0], weight_point_5[1], coordinate_i) + f(weight_point_6[0],weight_point_6[1], coordinate_i)
                           + f(weight_point_7[0], weight_point_7[1], coordinate_i))))
        if category=="P2_inv":
            weight_point_1 = [coordinate_i[0]-(1.0/3)*Auxiliary_methods.h,coordinate_i[1]-(1.0/3)*Auxiliary_methods.h]
            weight_point_2 = [coordinate_i[0]-((6.0+np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]-((6.0+np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_3 = [coordinate_i[0]-((9.0-2.0*np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]-((6.0+np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_4 = [coordinate_i[0]-((6.0+np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]-((9.0-2.0*np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_5 = [coordinate_i[0]-((6.0-np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]-((6.0-np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_6 = [coordinate_i[0]-((9.0+2.0*np.sqrt(15))/21)*Auxiliary_methods.h,coordinate_i[1]-((6.0-np.sqrt(15))/21)*Auxiliary_methods.h]
            weight_point_7 = [coordinate_i[0]-((6.0-np.sqrt(15))/21)* Auxiliary_methods.h,coordinate_i[1]-((9.0+2.0*np.sqrt(15))/21)*Auxiliary_methods.h]
            quadrature=(2.0*self.area*(9/80*f(weight_point_1[0],weight_point_1[1],coordinate_i)+((155.0+np.sqrt(15))/2400)*
                              (f(weight_point_2[0],weight_point_2[1],coordinate_i)+f(weight_point_3[0],weight_point_3[1],coordinate_i)
                               +f(weight_point_4[0],weight_point_4[1],coordinate_i))+((155.0-np.sqrt(15))/2400)*
                           (f(weight_point_5[0],weight_point_5[1],coordinate_i)+f(weight_point_6[0],weight_point_6[1],coordinate_i)
                            +f(weight_point_7[0],weight_point_7[1],coordinate_i))))
        return quadrature

    def Gauss_quadrature_local_coefficients(self, coordinate_i, coordinate_j, coordinate_k):
        '''Use Gauss quadrature formula with midpoints of the three sides.You can select the type, including P1 finite element,
        P2 finite element in a positive triangle, and P2 finite element in an inverted triangle'''



        if self.type=='P1':
            '''Compute three midpoints on three edges'''
            midpoint_ij = [(coordinate_i[0] + coordinate_j[0]) / 2, (coordinate_i[1] + coordinate_j[1]) / 2]
            midpoint_ik = [(coordinate_i[0] + coordinate_k[0]) / 2, (coordinate_i[1] + coordinate_k[1]) / 2]
            midpoint_jk = [(coordinate_j[0] + coordinate_k[0]) / 2, (coordinate_j[1] + coordinate_k[1]) / 2]
            '''Store aii, aij, aik, ajj, ajk, akk'''
            local_coefficient = np.zeros(6)
            '''aii'''
            local_coefficient[0]=Auxiliary_methods.area/3*(self.P1_element_sti_function_ii(midpoint_ij[0],midpoint_ij[1],coordinate_j,coordinate_k,coordinate_i)+
                                  self.P1_element_sti_function_ii(midpoint_ik[0],midpoint_ik[1],coordinate_j,coordinate_k,coordinate_i)+
                                  self.P1_element_sti_function_ii(midpoint_jk[0],midpoint_jk[1],coordinate_j,coordinate_k,coordinate_i))
            '''aij'''
            local_coefficient[1]=Auxiliary_methods.area/3*(self.P1_element_sti_function_ij(midpoint_ij[0],midpoint_ij[1],coordinate_i,coordinate_j,coordinate_k)+
                                  self.P1_element_sti_function_ij(midpoint_ik[0],midpoint_ik[1],coordinate_i,coordinate_j,coordinate_k)+
                                  self.P1_element_sti_function_ij(midpoint_jk[0],midpoint_jk[1],coordinate_i,coordinate_j,coordinate_k))
            '''aik'''
            local_coefficient[2] = (Auxiliary_methods.area / 3 *
                                (self.P1_element_sti_function_ij(midpoint_ij[0], midpoint_ij[1], coordinate_i, coordinate_k,coordinate_j) +
                                self.P1_element_sti_function_ij(midpoint_ik[0], midpoint_ik[1], coordinate_i, coordinate_k,coordinate_j) +
                                self.P1_element_sti_function_ij(midpoint_jk[0], midpoint_jk[1], coordinate_i, coordinate_k,coordinate_j)))
            '''ajj'''
            local_coefficient[3] = Auxiliary_methods.area / 3 * (
                        self.P1_element_sti_function_ii(midpoint_ij[0], midpoint_ij[1], coordinate_k, coordinate_i,coordinate_j) +
                        self.P1_element_sti_function_ii(midpoint_ik[0], midpoint_ik[1], coordinate_k, coordinate_i,coordinate_j) +
                        self.P1_element_sti_function_ii(midpoint_jk[0], midpoint_jk[1], coordinate_k, coordinate_i,coordinate_j))
            '''ajk'''
            local_coefficient[4] = Auxiliary_methods.area / 3 * (
                        self.P1_element_sti_function_ij(midpoint_ij[0], midpoint_ij[1], coordinate_j, coordinate_k,coordinate_i) +
                        self.P1_element_sti_function_ij(midpoint_ik[0], midpoint_ik[1], coordinate_j, coordinate_k,coordinate_i) +
                        self.P1_element_sti_function_ij(midpoint_jk[0], midpoint_jk[1], coordinate_j, coordinate_k,coordinate_i))
            '''akk'''
            local_coefficient[5] = Auxiliary_methods.area / 3 * (
                    self.P1_element_sti_function_ii(midpoint_ij[0], midpoint_ij[1], coordinate_i, coordinate_j,coordinate_k) +
                    self.P1_element_sti_function_ii(midpoint_ik[0], midpoint_ik[1], coordinate_i, coordinate_j,coordinate_k) +
                    self.P1_element_sti_function_ii(midpoint_jk[0], midpoint_jk[1], coordinate_i, coordinate_j,coordinate_k))


        if self.type=="P2_pos":
            '''aii'''
            local_coefficient=np.zeros(21)

            local_coefficient[0] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_pos_ii, "P2_pos")
            '''aij'''
            local_coefficient[1] =self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_ij,"P2_pos")

            '''aik'''
            local_coefficient[2] =self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_ik,"P2_pos")

            '''ai_ij'''
            local_coefficient[3]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_i_ij,"P2_pos")

            '''ai_jk'''
            local_coefficient[4]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_i_jk,"P2_pos")

            '''ai_ki'''
            local_coefficient[5]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_i_ki,"P2_pos")

            '''ajj'''
            local_coefficient[6] =self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_jj,"P2_pos")

            '''ajk==0'''
            local_coefficient[7]=0.0

            '''aj_ij'''
            local_coefficient[8]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_j_ij,"P2_pos")

            '''aj_jk'''
            local_coefficient[9]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_j_jk,"P2_pos")

            '''aj_ki'''
            local_coefficient[10]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_j_ki,"P2_pos")

            '''akk'''
            local_coefficient[11] =self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_kk,"P2_pos")

            '''ak_ij'''
            local_coefficient[12]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_k_ij,"P2_pos")

            '''ak_jk'''
            local_coefficient[13]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_k_jk,"P2_pos")

            '''ak_ki'''
            local_coefficient[14]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_k_ki,"P2_pos")

            '''aij_ij'''
            local_coefficient[15]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_ij_ij,"P2_pos")

            '''aij_jk'''
            local_coefficient[16]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_ij_jk,"P2_pos")

            '''aij_ki'''
            local_coefficient[17]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_ij_ki,"P2_pos")

            '''ajk_jk'''
            local_coefficient[18]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_jk_jk,"P2_pos")

            '''ajk_ki'''
            local_coefficient[19]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_jk_ki,"P2_pos")

            '''aki_ki'''
            local_coefficient[20]=self.Gauss_quadrature_P2(coordinate_i,self.P2_element_sti_function_pos_ki_ki,"P2_pos")



        if self.type=="P2_inv":
            '''aii'''
            local_coefficient=np.zeros(21)

            local_coefficient[0] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_ii,"P2_inv")
            '''aij'''
            local_coefficient[1] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_ij,"P2_inv")

            '''aik'''
            local_coefficient[2] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_ik,"P2_inv")

            '''ai_ij'''
            local_coefficient[3] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_i_ij,"P2_inv")

            '''ai_jk'''
            local_coefficient[4] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_i_jk,"P2_inv")

            '''ai_ki'''
            local_coefficient[5] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_i_ki,"P2_inv")

            '''ajj'''
            local_coefficient[6] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_jj,"P2_inv")

            '''ajk==0'''
            local_coefficient[7] = 0.0

            '''aj_ij'''
            local_coefficient[8] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_j_ij,"P2_inv")

            '''aj_jk'''
            local_coefficient[9] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_j_jk,"P2_inv")

            '''aj_ki'''
            local_coefficient[10] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_j_ki,"P2_inv")

            '''akk'''
            local_coefficient[11] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_kk,"P2_inv")

            '''ak_ij'''
            local_coefficient[12] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_k_ij,"P2_inv")

            '''ak_jk'''
            local_coefficient[13] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_k_jk,"P2_inv")

            '''ak_ki'''
            local_coefficient[14] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_k_ki, "P2_inv")

            '''aij_ij'''
            local_coefficient[15] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_ij_ij,"P2_inv")

            '''aij_jk'''
            local_coefficient[16] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_ij_jk,"P2_inv")

            '''aij_ki'''
            local_coefficient[17] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_ij_ki,"P2_inv")

            '''ajk_jk'''
            local_coefficient[18] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_jk_jk,"P2_inv")

            '''ajk_ki'''
            local_coefficient[19] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_jk_ki,"P2_inv")

            '''aki_ki'''
            local_coefficient[20] = self.Gauss_quadrature_P2(coordinate_i, self.P2_element_sti_function_inv_ki_ki,"P2_inv")


        return local_coefficient

    def Gauss_quadrature_local_load(self, coordinate_i, coordinate_j, coordinate_k):
        '''Use Gauss quadrature formula with midpoints of the three sides.You can select the type, including P1 finite element,
                P2 finite element in a positive triangle, and P2 finite element in an inverted triangle'''

        if self.type=="P1":
            '''Compute three midpoints on three edge'''
            load = np.zeros(3)
            midpoint_ij = [(coordinate_i[0] + coordinate_j[0]) / 2, (coordinate_i[1] + coordinate_j[1]) / 2]
            # midpoint_ij = midpoint_ij * (1.0 / 2)
            midpoint_ik = [(coordinate_i[0] + coordinate_k[0]) / 2, (coordinate_i[1] + coordinate_k[1]) / 2]
            # midpoint_ik = midpoint_ik * (1.0 / 2)
            midpoint_jk = [(coordinate_j[0] + coordinate_k[0]) / 2, (coordinate_j[1] + coordinate_k[1]) / 2]
            # midpoint_jk = midpoint_jk * (1.0 / 2)
            '''We use the three-point quadrature formula. For the P1 finite element, we solve using three midpoints'''
            load[0]=self.area/3*(self.force_function(midpoint_ij[0],midpoint_ij[1])*
                                 Auxiliary_methods.P1_element_basis_function(midpoint_ij[0],midpoint_ij[1],coordinate_j,coordinate_k)+
                                 self.force_function(midpoint_ik[0],midpoint_ik[1])*
                                 Auxiliary_methods.P1_element_basis_function(midpoint_ik[0],midpoint_ik[1],coordinate_j,coordinate_k)+
                                 self.force_function(midpoint_jk[0],midpoint_jk[1])*
                                 Auxiliary_methods.P1_element_basis_function(midpoint_jk[0],midpoint_jk[1],coordinate_j,coordinate_k))
            load[1] = self.area / 3 * (self.force_function(midpoint_ij[0], midpoint_ij[1]) *
                                       Auxiliary_methods.P1_element_basis_function(midpoint_ij[0], midpoint_ij[1], coordinate_k,coordinate_i) +
                                       self.force_function(midpoint_ik[0], midpoint_ik[1]) *
                                       Auxiliary_methods.P1_element_basis_function(midpoint_ik[0], midpoint_ik[1], coordinate_k,coordinate_i) +
                                       self.force_function(midpoint_jk[0], midpoint_jk[1]) *
                                       Auxiliary_methods.P1_element_basis_function(midpoint_jk[0], midpoint_jk[1], coordinate_k,coordinate_i))
            load[2] = self.area / 3 * (self.force_function(midpoint_ij[0], midpoint_ij[1]) *
                                       Auxiliary_methods.P1_element_basis_function(midpoint_ij[0], midpoint_ij[1], coordinate_i,coordinate_j) +
                                       self.force_function(midpoint_ik[0], midpoint_ik[1]) *
                                       Auxiliary_methods.P1_element_basis_function(midpoint_ik[0], midpoint_ik[1], coordinate_i,coordinate_j) +
                                       self.force_function(midpoint_jk[0], midpoint_jk[1]) *
                                       Auxiliary_methods.P1_element_basis_function(midpoint_jk[0], midpoint_jk[1], coordinate_i,coordinate_j))

        if self.type=="P2_pos":
            '''
            We use the three-point quadrature formula.For the P2 finite element,
             we use the three points (1/6, 1/6), (2/3, 1/6), and (1/6, 2/3). 
            def P2_element_pos_i_basis(self, x, y, coordinate_i):
                   def P2_element_pos_j_basis(self, y, coordinate_i):
                   def P2_element_pos_k_basis(self, x, coordinate_i):'''
            load=np.zeros(6)
            'the integral of f\phi_i over the traingle element'
            integrand_function=lambda x,y,coordinate_i:self.force_function(x,y)*Auxiliary_methods.P2_element_pos_i_basis(x,y,coordinate_i)
            load[0] =self.Gauss_quadrature_P2(coordinate_i,integrand_function,"P2_pos")
            'the integral of f\phi_j over the traingle element'
            integrand_function=lambda x,y,coordinate_i:self.force_function(x,y)*Auxiliary_methods.P2_element_pos_j_basis(x,y,coordinate_i)
            load[1] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_pos")
            'the integral of f\phi_k over the traingle element'
            integrand_function=lambda x,y,coordinate_i:self.force_function(x,y)*Auxiliary_methods.P2_element_pos_k_basis(x,y,coordinate_i)
            load[2] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_pos")
            'the integral of f\phi_ij over the traingle element'
            integrand_function=lambda x,y,coordinate_i:self.force_function(x,y)*Auxiliary_methods.P2_element_pos_ij_basis(x,y,coordinate_i)
            load[3] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_pos")
            'the integral of f\phi_jk over the traingle element'
            integrand_function=lambda x,y,coordinate_i:self.force_function(x,y)*Auxiliary_methods.P2_element_pos_jk_basis(x,y,coordinate_i)
            load[4] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_pos")
            'the integral of f\phi_ki over the traingle element'
            integrand_function=lambda x,y,coordinate_i:self.force_function(x,y)*Auxiliary_methods.P2_element_pos_ki_basis(x,y,coordinate_i)
            load[5] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_pos")


        if self.type == "P2_inv":
            '''    def P2_element_inv_i_basis(self, x, y, coordinate_i):
            def P2_element_inv_j_basis(self, y, coordinate_i):
            def P2_element_inv_k_basis(self, x, coordinate_i):'''
            load = np.zeros(6)
            'the integral of f\phi_i over the traingle element'
            integrand_function = lambda x, y, coordinate_i: self.force_function(x,y) * Auxiliary_methods.P2_element_inv_i_basis(x, y, coordinate_i)
            load[0] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_inv")
            'the integral of f\phi_j over the traingle element'
            integrand_function = lambda x, y, coordinate_i: self.force_function(x,y) * Auxiliary_methods.P2_element_inv_j_basis(x, y, coordinate_i)
            load[1] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_inv")
            'the integral of f\phi_k over the traingle element'
            integrand_function = lambda x, y, coordinate_i: self.force_function(x,y) * Auxiliary_methods.P2_element_inv_k_basis(x, y, coordinate_i)
            load[2] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_inv")
            'the integral of f\phi_ij over the traingle element'
            integrand_function = lambda x, y, coordinate_i: self.force_function(x,y) * Auxiliary_methods.P2_element_inv_ij_basis(x, y, coordinate_i)
            load[3] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_inv")
            'the integral of f\phi_jk over the traingle element'
            integrand_function = lambda x, y, coordinate_i: self.force_function(x,y) * Auxiliary_methods.P2_element_inv_jk_basis(x, y, coordinate_i)
            load[4] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_inv")
            'the integral of f\phi_ki over the traingle element'
            integrand_function = lambda x, y, coordinate_i: self.force_function(x,y) * Auxiliary_methods.P2_element_inv_ki_basis(x, y, coordinate_i)
            load[5] = self.Gauss_quadrature_P2(coordinate_i, integrand_function, "P2_inv")
        return load

    def addlocal_stiffness_matrix(self,global_coe_matrix:np.array):
        '''The type includes the selection of finite elements, including P1 finite element,
         P2 finite element positive triangle, and P2 finite element inverted triangle.
         P1:
         For the P1 triangle element, three vertices are sorted in counterclockwise order
         phi_i=|[(xj*yk-xk*yj)+(yj-yk)*x+(xk-xj)*y]/(2*area)|
         gra phi_i=[(yj-yk)/(2*area),(xk-xj)/(2*area)] if phi_i>=0
         gra phi_i=-[(yj-yk)/(2*area),(xk-xj)/(2*area)] if phi_i><0
         P2:
          For the positive triangle, the i vertex is the bottom-left vertex, and the i, j, k vertices
          are sorted in counterclockwise order, that is, xj=xi, yj=yi+h, xk=xi+h, yk=yi.
          phi_i=(1-(x-xi)/h-(y-yi)/h)*(1-2(x-xi)/h-2(y-yi)/h)
          gra phi_i=[(4/(h**2))*(x+y-xi-yi)-3/h,(4/(h**2))*(x+y-xi-yi)-3/h]
          phi_j=2*((y-yi)**2)/(h**2)-(y-yi)/h
          gra phi_j=[0,4*(y-yi)/(h**2)-1/h]
          phi_k=2*((x-xi)**2)/(h**2)-(x-xi)/h
          gra phi_k=[4*(x-xi)/(h**2)-1/h,0]
          For the inverted triangle, the i vertex is the upper-right vertex, and the i,j,k vertices
          are sorted in counterclockwise order, that is, xj=xi, yj=yi-h, xk=xi-h, yk=yi
          phi_i=(1+(x-xi)/h+(y-yi)/h)*(1+2(x-xi)/h+2(y-yi)/h)
          gra phi_i=[(4/(h**2))*(x+y-xi-yi)+3/h,(4/(h**2))*(x+y-xi-yi)+3/h]
          phi_j=2*((y-yi)**2)/(h**2)+(y-yi)/h
          gra phi_j=[0,4*(y-yi)/(h**2)+1/h]
          phi_k=2*((x-xi)**2)/(h**2)+(x-xi)/h
          gra phi_k=[4*(x-xi)/(h**2)+1/h,0]
          '''
        if self.type=='P1':
            global_i=Auxiliary_methods.global_index(self.i)
            global_j=Auxiliary_methods.global_index(self.j)
            global_k=Auxiliary_methods.global_index(self.k)
            sub_index=[global_i,global_j,global_k]
            i_coordinate=Auxiliary_methods.getpoint(self.i)
            j_coordinate=Auxiliary_methods.getpoint(self.j)
            k_coordinate=Auxiliary_methods.getpoint(self.k)
            local_coe=self.Gauss_quadrature_local_coefficients(i_coordinate,j_coordinate,k_coordinate)
            local_coe_matrix=np.zeros((3,3))
            local_coe_matrix[0, 0] = local_coe[0]
            local_coe_matrix[0, 1] = local_coe[1]
            local_coe_matrix[0, 2] = local_coe[2]
            local_coe_matrix[1, 1] = local_coe[3]
            local_coe_matrix[1, 2] = local_coe[4]
            local_coe_matrix[2, 2] = local_coe[5]
            local_coe_matrix[1, 0] = local_coe[1]
            local_coe_matrix[2, 0] = local_coe[2]
            local_coe_matrix[2, 1] = local_coe[4]
            global_coe_matrix[np.ix_(sub_index, sub_index)] += local_coe_matrix
        if self.type=='P2_pos' or self.type=='P2_inv':
            i_coordinate = Auxiliary_methods.getpoint_P2(self.i)
            j_coordinate = Auxiliary_methods.getpoint_P2(self.j)
            k_coordinate = Auxiliary_methods.getpoint_P2(self.k)
            self.ij=[int((self.i[0]+self.j[0])/2),int((self.i[1]+self.j[1])/2)]
            self.jk=[int((self.j[0]+self.k[0])/2),int((self.j[1]+self.k[1])/2)]
            self.ki=[int((self.k[0]+self.i[0])/2),int((self.k[1]+self.i[1])/2)]
            global_i = Auxiliary_methods.global_index_P2(self.i)
            global_j = Auxiliary_methods.global_index_P2(self.j)
            global_k = Auxiliary_methods.global_index_P2(self.k)
            global_ij=Auxiliary_methods.global_index_P2(self.ij)
            global_jk=Auxiliary_methods.global_index_P2(self.jk)
            global_ki=Auxiliary_methods.global_index_P2(self.ki)
            sub_index = [global_i, global_j, global_k,global_ij,global_jk,global_ki]
            local_coe = self.Gauss_quadrature_local_coefficients(i_coordinate, j_coordinate, k_coordinate)
            local_coe_matrix = np.zeros((6, 6))
            local_coe_matrix[0,1:]=local_coe[1:6]
            local_coe_matrix[1,2:]=local_coe[7:11]
            local_coe_matrix[2,3:]=local_coe[12:15]
            local_coe_matrix[3,4:]=local_coe[16:18]
            local_coe_matrix[4,5]=local_coe[19]
            local_coe_matrix=(local_coe_matrix+local_coe_matrix.T)
            local_coe_matrix[0,0]=local_coe[0]
            local_coe_matrix[1,1]=local_coe[6]
            local_coe_matrix[2,2]=local_coe[11]
            local_coe_matrix[3,3]=local_coe[15]
            local_coe_matrix[4,4]=local_coe[18]
            local_coe_matrix[5,5]=local_coe[20]
            global_coe_matrix[np.ix_(sub_index, sub_index)] += local_coe_matrix



    def addlocal_load_vector(self,global_load_vector:np.array):
        if self.type=='P1':
            global_i=Auxiliary_methods.global_index(self.i)
            global_j = Auxiliary_methods.global_index(self.j)
            global_k = Auxiliary_methods.global_index(self.k)
            i_coordinate = Auxiliary_methods.getpoint(self.i)
            j_coordinate = Auxiliary_methods.getpoint(self.j)
            k_coordinate = Auxiliary_methods.getpoint(self.k)
            load_local_vector=self.Gauss_quadrature_local_load(i_coordinate,j_coordinate,k_coordinate)
            global_load_vector[global_i]=global_load_vector[global_i]+load_local_vector[0]
            global_load_vector[global_j] = global_load_vector[global_j] + load_local_vector[1]
            global_load_vector[global_k] = global_load_vector[global_k] + load_local_vector[2]
        if self.type=='P2_pos' or self.type=='P2_inv':
            self.ij = [int((self.i[0] + self.j[0]) / 2), int((self.i[1] + self.j[1]) / 2)]
            self.jk = [int((self.j[0] + self.k[0]) / 2), int((self.j[1] + self.k[1]) / 2)]
            self.ki = [int((self.k[0] + self.i[0]) / 2), int((self.k[1] + self.i[1]) / 2)]
            global_i = Auxiliary_methods.global_index_P2(self.i)
            global_j = Auxiliary_methods.global_index_P2(self.j)
            global_k = Auxiliary_methods.global_index_P2(self.k)
            global_ij = Auxiliary_methods.global_index_P2(self.ij)
            global_jk = Auxiliary_methods.global_index_P2(self.jk)
            global_ki = Auxiliary_methods.global_index_P2(self.ki)
            i_coordinate = Auxiliary_methods.getpoint_P2(self.i)
            j_coordinate = Auxiliary_methods.getpoint_P2(self.j)
            k_coordinate = Auxiliary_methods.getpoint_P2(self.k)
            load_local_vector = self.Gauss_quadrature_local_load(i_coordinate, j_coordinate, k_coordinate)
            global_load_vector[global_i] = global_load_vector[global_i] + load_local_vector[0]
            global_load_vector[global_j] = global_load_vector[global_j] + load_local_vector[1]
            global_load_vector[global_k] = global_load_vector[global_k] + load_local_vector[2]
            global_load_vector[global_ij]=global_load_vector[global_ij]+load_local_vector[3]
            global_load_vector[global_jk]=global_load_vector[global_jk]+load_local_vector[4]
            global_load_vector[global_ki]=global_load_vector[global_ki]+load_local_vector[5]


if __name__=='__main__':

    '''P2'''
    category="P1"
    n_array=np.array([8,16,32,64,128])
    L2_relative_error_array = []
    time_array=[]
    L_infinity_relative_error_array = []
    h_array = []
    for n in n_array:
        Auxiliary_methods.Nx=n
        Auxiliary_methods.Ny=n
        Auxiliary_methods.h=1.0/Auxiliary_methods.Nx
        h_array=np.append(h_array,Auxiliary_methods.h)
        Auxiliary_methods.area=1.0/2*(Auxiliary_methods.h**2)
        start_time = time.time()
        if category=="P1":
            element_list = []
            for ix in np.arange(Auxiliary_methods.Nx):
                for iy in np.arange(Auxiliary_methods.Ny):
                    '''def __init__(self,i,j,k,Nx,Ny,type):'''
                    element_list.append(TriangleFEM((ix, iy), (ix, iy + 1), (ix + 1, iy), Auxiliary_methods.Nx, Auxiliary_methods.Ny, "P1",-1.0,1.0))
                    element_list.append(TriangleFEM((ix + 1, iy + 1), (ix + 1, iy), (ix, iy + 1), Auxiliary_methods.Nx, Auxiliary_methods.Ny,"P1",-1.0,1.0))
            global_stiffness = np.zeros(((Auxiliary_methods.Nx + 1) * (Auxiliary_methods.Ny + 1), (Auxiliary_methods.Nx + 1) * (Auxiliary_methods.Ny + 1)))
            '''def addlocal_stiffness_matrix(self, global_coe_matrix: np.array):'''
            [te.addlocal_stiffness_matrix(global_stiffness) for te in element_list]
            interior_idx = ((Auxiliary_methods.Ny + 1) * np.arange(1, Auxiliary_methods.Nx).reshape(Auxiliary_methods.Nx - 1, 1)
                        + np.arange(1, Auxiliary_methods.Ny).reshape(1, Auxiliary_methods.Ny - 1))
            interior_idx = interior_idx.ravel()
            global_stiffness = global_stiffness[np.ix_(interior_idx, interior_idx)]
            global_load = np.zeros((Auxiliary_methods.Nx + 1) * (Auxiliary_methods.Ny + 1))
            [te.addlocal_load_vector(global_load) for te in element_list]
            global_load = global_load[interior_idx]
            coe_sub = np.linalg.solve(global_stiffness, global_load)
            coe=np.zeros((Auxiliary_methods.Nx+1)*(Auxiliary_methods.Ny+1))
            coe[interior_idx]=coe_sub
            '''Computation of error'''
            L2_error=Auxiliary_methods.L2_relative_error(coe,'P1')
            L2_relative_error_array=np.append(L2_relative_error_array,L2_error)
            L_infinity_error=Auxiliary_methods.L_infinity_relative_error(coe,'P1')
            L_infinity_relative_error_array=np.append(L_infinity_relative_error_array,L_infinity_error)
            # H1_semi_norm_error=Auxiliary_methods.H1_seminorm_relative_norm(coe,'P1')
            # print(f"H1_semi_norm_error={H1_semi_norm_error}")
            res = coe.reshape(Auxiliary_methods.Nx+1, Auxiliary_methods.Ny+1)
            res = np.pad(res, pad_width=1, mode='constant', constant_values=0)
            res_plot=res[:Auxiliary_methods.Nx,:Auxiliary_methods.Ny]
        if category=="P2":
            element_list = []
            for ix in np.arange(Auxiliary_methods.Nx):
                for iy in np.arange(Auxiliary_methods.Ny):
                    '''def __init__(self,i,j,k,Nx,Ny,type):'''
                    element_list.append(TriangleFEM((int(2*ix), int(2*iy)), (int(2*ix), int(2*iy + 2)), (int(2*ix + 2), int(2*iy)), Auxiliary_methods.Nx, Auxiliary_methods.Ny, "P2_pos",-1.0,1.0))
                    element_list.append(TriangleFEM((int(2*ix + 2), int(2*iy + 2)), (int(2*ix + 2), int(2*iy)), (int(2*ix), int(2*iy + 2)), Auxiliary_methods.Nx, Auxiliary_methods.Ny,"P2_inv",-1.0,1.0))
            global_stiffness=np.zeros(((2*Auxiliary_methods.Nx+1)*(2*Auxiliary_methods.Ny+1),(2*Auxiliary_methods.Nx+1)*(2*Auxiliary_methods.Ny+1)))
            '''def addlocal_stiffness_matrix(self, global_coe_matrix: np.array):'''
            [te.addlocal_stiffness_matrix(global_stiffness) for te in element_list]
            interior_idx = ((2*Auxiliary_methods.Ny + 1) * np.arange(1, 2*Auxiliary_methods.Nx).reshape(2*Auxiliary_methods.Nx - 1, 1)
                            + np.arange(1, 2*Auxiliary_methods.Ny).reshape(1, 2*Auxiliary_methods.Ny - 1))
            interior_idx = interior_idx.ravel()
            global_stiffness = global_stiffness[np.ix_(interior_idx, interior_idx)]
            global_load = np.zeros((2*Auxiliary_methods.Nx + 1) * (2*Auxiliary_methods.Ny + 1))
            [te.addlocal_load_vector(global_load) for te in element_list]
            global_load = global_load[interior_idx]
            coe_sub = np.linalg.solve(global_stiffness, global_load)
            coe = np.zeros((2*Auxiliary_methods.Nx + 1) * (2*Auxiliary_methods.Ny + 1))
            coe[interior_idx] = coe_sub
            '''Computation of error'''
            L2_error = Auxiliary_methods.L2_relative_error(coe, 'P2')
            L2_relative_error_array=np.append(L2_relative_error_array,L2_error)
            L_infinity_error = Auxiliary_methods.L_infinity_relative_error(coe, 'P2')
            L_infinity_relative_error_array = np.append(L_infinity_relative_error_array, L_infinity_error)
        end_time = time.time()
        elapsed_time = end_time - start_time
        time_array=np.append(time_array,elapsed_time)
    log_h_array = np.log(h_array)
    print(f"L2_error:{L2_relative_error_array}")
    print(f"L_infinity_error:{L_infinity_relative_error_array}")
    print(f'program running time:{time_array}')
    log_L2_relative_error = np.log(L2_relative_error_array)
    log_L_infinity_relative_error = np.log(L_infinity_relative_error_array)
    plt.plot(log_h_array, log_L2_relative_error, label=f'(log_L2_error)-(log_h)')
    # 添加标签和标题
    plt.xlabel('$\log(h)$', fontsize=12)
    plt.ylabel('$\log(L2-error)$', fontsize=12)
    plt.title('Log-Log Plot of L2 Error Convergence', fontsize=14)
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.show()
    plt.plot(log_h_array, log_L_infinity_relative_error, label=f'(log_L_infinity_error)-(log_h)')
    # 添加标签和标题
    plt.xlabel('$\log(h)$', fontsize=12)
    plt.ylabel('$\log(L-infinity-error)$', fontsize=12)
    plt.title('Log-Log Plot of L_infinity Error Convergence', fontsize=14)
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.show()










